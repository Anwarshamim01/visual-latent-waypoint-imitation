"""Frozen-target action-conditioned JEPA with a predictive VLA policy path."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .util import autocast


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__(); self.base = base; self.multiplier = alpha/rank
        self.in_features = base.in_features; self.out_features = base.out_features
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5)); nn.init.zeros_(self.b.weight)

    def forward(self, x): return self.base(x)+self.b(self.a(x))*self.multiplier


def add_lora(decoder, rank, alpha):
    decoder.requires_grad_(False)
    targets = [(name,m) for name,m in decoder.named_modules() if name.endswith(("q_proj","v_proj"))]
    if not targets: raise ValueError("Expected Qwen q_proj and v_proj modules")
    for name, module in targets:
        parent, _, child = name.rpartition(".")
        setattr(decoder.get_submodule(parent), child, LoRALinear(module,rank,alpha))


def frozen_latent(features):
    # No trainable target projector and no target collapse through co-adaptation.
    # This does not guarantee a useful predictor: variance and persistence tests remain necessary.
    return F.layer_norm(features.float(), (features.shape[-1],), eps=1e-5)


def instruction_text(instruction):
    return "UAV flight instruction: "+instruction+"\nPredict local future flight waypoints."


def tokenize(tokenizer, instructions, cfg, device):
    texts = [instruction_text(s if cfg.variant != "no_language" else "") for s in instructions]
    result = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    # Fail visibly rather than silently chopping the object/direction off long instructions.
    if result["input_ids"].shape[1] > cfg.max_text_tokens:
        raise ValueError("Instruction exceeds max_text_tokens; increase it before a fresh run")
    return result["input_ids"].to(device), result["attention_mask"].to(device)


class Policy(nn.Module):
    def __init__(self, cfg, stats, decoder=None):
        super().__init__(); self.cfg = cfg
        for key in ("action_mean","action_scale","mean_yaw","state_mean","state_scale"):
            self.register_buffer(key, torch.tensor(stats[key],dtype=torch.float32))
        if decoder is None:
            from transformers import AutoModel
            decoder = AutoModel.from_pretrained(cfg.qwen_model, revision=cfg.qwen_revision,
                cache_dir=str(Path(cfg.assets_root)/"huggingface"), local_files_only=not cfg.allow_download,
                attn_implementation="sdpa")
        self.decoder = decoder; add_lora(decoder,cfg.adapter_rank,cfg.adapter_alpha)
        decoder.config.use_cache = False
        if cfg.gradient_checkpointing:
            decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        width = decoder.config.hidden_size; self.width = width
        self.visual = nn.Sequential(nn.Linear(cfg.vision_dim,width),nn.LayerNorm(width))
        self.history_position = nn.Parameter(torch.randn(cfg.history,4,width)*.01)
        self.state_projector = nn.Linear(8,width)
        self.query = nn.Parameter(torch.randn(1,1,width)*.01)
        self.coarse = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,cfg.horizon*5))
        self.world = nn.Sequential(nn.Linear(width+cfg.horizon*5,cfg.world_width),nn.SiLU(),
            nn.LayerNorm(cfg.world_width),nn.Linear(cfg.world_width,4*cfg.vision_dim))
        self.imagination = nn.Sequential(nn.Linear(4*cfg.vision_dim,width),nn.LayerNorm(width),nn.SiLU())
        self.refine = nn.Sequential(nn.Linear(width*2+cfg.horizon*5,width),nn.SiLU(),nn.Linear(width,cfg.horizon*5))
        # Start at the explicit persistence baseline; learn residual visual change.
        nn.init.zeros_(self.world[-1].weight); nn.init.zeros_(self.world[-1].bias)
        for head in (self.coarse[-1], self.refine[-1]):
            nn.init.normal_(head.weight,std=.001); nn.init.zeros_(head.bias)
        # sin/cos yaw starts at [0,1]. Refinement predicts an unconstrained complete chunk.
        with torch.no_grad():
            self.coarse[-1].bias.reshape(cfg.horizon,5)[:,4] = 1
            self.refine[-1].bias.reshape(cfg.horizon,5)[:,4] = 1

    def encode(self, features, history_mask, state, ids, text_mask):
        z = frozen_latent(features)
        if self.cfg.variant == "no_vision": z = torch.zeros_like(z)
        visual = self.visual(z)+self.history_position[None]
        visual = visual.flatten(1,2)
        vm = history_mask[:,:,None].expand(-1,-1,4).flatten(1,2).long()
        state = (state.float()-self.state_mean)/self.state_scale
        if self.cfg.variant == "no_state": state = torch.zeros_like(state)
        proprio = self.state_projector(state)[:,None]
        text = self.decoder.get_input_embeddings()(ids)
        joint = torch.cat([visual,proprio,text,self.query.expand(len(z),-1,-1)],dim=1)
        one = torch.ones(len(z),1,device=z.device,dtype=torch.long)
        mask = torch.cat([vm,one,text_mask.long(),one],dim=1)
        positions = mask.cumsum(-1)-1; positions.masked_fill_(mask==0,0)
        hidden = self.decoder(inputs_embeds=joint,attention_mask=mask,position_ids=positions,
            use_cache=False,return_dict=True).last_hidden_state
        return hidden[:,-1]

    def decode_action(self, raw):
        raw = raw.reshape(-1,self.cfg.horizon,5).float()
        xyz = raw[:,:,:3]*self.action_scale+self.action_mean
        pair = raw[:,:,3:5]
        safe_pair = torch.where((pair.square().sum(-1)<1e-8)[:,:,None],
            pair.new_tensor([0.,1.]),pair)
        yaw = torch.atan2(safe_pair[:,:,0],safe_pair[:,:,1])
        return torch.cat([xyz,yaw[:,:,None]],dim=-1)

    def action_embedding(self, action):
        xyz = (action[:,:,:3].float()-self.action_mean)/self.action_scale
        yaw = action[:,:,3].float()
        return torch.cat([xyz,torch.sin(yaw)[:,:,None],torch.cos(yaw)[:,:,None]],dim=-1).flatten(1)

    def predict_future(self, context, action, current):
        embedding = self.action_embedding(action)
        if self.cfg.variant == "context_only":
            embedding = torch.zeros_like(embedding)
        delta = self.world(torch.cat([context.float(),embedding],dim=-1))
        return current+delta.reshape(-1,4,self.cfg.vision_dim)

    def forward(self, features, history_mask, state, ids, text_mask):
        # This signature deliberately cannot receive future observations or expert actions.
        with autocast(self.cfg,features.device):
            context = self.encode(features,history_mask,state,ids,text_mask)
        with torch.autocast(device_type=features.device.type,enabled=False):
            context = context.float(); raw_coarse = self.coarse(context)
            coarse = self.decode_action(raw_coarse)
            current = frozen_latent(features[:,-1])
            if self.cfg.variant == "no_vision": current = torch.zeros_like(current)
            imagined = self.predict_future(context,coarse,current) if self.cfg.uses_forecast else current
            if self.cfg.variant == "direct_bc":
                raw_refined = raw_coarse
            else:
                imagined_token = self.imagination(imagined.flatten(1))
                raw_refined = self.refine(torch.cat([context,imagined_token,self.action_embedding(coarse)],dim=-1))
            action = self.decode_action(raw_refined)
        return {"action":action,"coarse":coarse,"raw_action":raw_refined.reshape(-1,self.cfg.horizon,5),
                "raw_coarse":raw_coarse.reshape(-1,self.cfg.horizon,5),"imagined":imagined,"context":context,
                "current":current}


def action_loss(prediction, target, mask, scale, raw=None):
    # Each example has equal weight regardless of how many valid future waypoints remain.
    translation = F.smooth_l1_loss(prediction[:,:,:3]/scale,target[:,:,:3]/scale,reduction="none").mean(-1)
    angle = 1-torch.cos(prediction[:,:,3]-target[:,:,3])
    value = translation+angle
    if raw is not None:
        value = value+.01*(raw[:,:,3:5].square().sum(-1)-1).square()
    return (value*mask).sum(-1)/mask.sum(-1).clamp_min(1)


def objective(model, output, batch):
    bc = action_loss(output["action"],batch["action"],batch["action_mask"],model.action_scale,output["raw_action"])
    coarse = action_loss(output["coarse"],batch["action"],batch["action_mask"],model.action_scale,output["raw_coarse"])
    if model.cfg.uses_latent_loss:
        # Full-horizon examples only: never treat terminal padding as a future observation/action.
        teacher = frozen_latent(batch["future"]).detach()
        safe_actions = batch["action"].clone()
        predicted = model.predict_future(output["context"],safe_actions,output["current"])
        jepa = F.smooth_l1_loss(predicted,teacher,reduction="none").mean((1,2))*batch["world_mask"]
    else: jepa = torch.zeros_like(bc)
    total = bc if model.cfg.variant == "direct_bc" else bc+model.cfg.coarse_weight*coarse+model.cfg.jepa_weight*jepa
    return total.mean(), {"loss":float(total.detach().mean()),"bc":float(bc.detach().mean()),
        "coarse_bc":float(coarse.detach().mean()),"jepa":float(jepa.detach().mean())}


def compact_state(model):
    parameters = dict(model.named_parameters())
    return {key: value.detach().cpu().clone() for key,value in model.state_dict().items()
            if key not in parameters or parameters[key].requires_grad}


def load_compact(model, state):
    expected = compact_state(model)
    if set(expected) != set(state): raise ValueError("Checkpoint task/adapter schema differs")
    for key in state:
        if expected[key].shape != state[key].shape: raise ValueError(f"Checkpoint shape mismatch: {key}")
    missing, unexpected = model.load_state_dict(state,strict=False)
    frozen = {key for key,value in model.named_parameters() if not value.requires_grad}
    if unexpected or set(missing) != frozen: raise ValueError("Checkpoint omitted a trainable parameter or buffer")
