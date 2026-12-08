"""Source compatibility for saved training runs."""

AMP_RETRY_PREDECESSOR = {'__init__.py': '272d74cb20d507a5b932e2bc1b791bd9e89ddade6e4cfb5b978052d87d293288',
 'assets.py': '68b5b5e97443aef648fac27c7f659ba3f31a5d2ffa3ac3a909c9a521625cff54',
 'batching.py': '983039b65476fd9fd088ccff47560efd443fbc948632a27185815e156a8662ce',
 'config.py': '31d63375727512354b45bc7bf0181c526bbbbb90aa0076e9e5a7dc9e72e5534c',
 'data.py': '9658fe57ae896ebcb9755f743063c393fd48e1bde54c39ea659e44520195cf53',
 'evaluate.py': '0aa56c584f5361b5b9bf97a1b418b8fd94b51d88c88ff08347c263047c38701c',
 'inference.py': 'c0c38483bd55539dc6ae0d5240a6e1eb8bb3747e6be7710e209cc56e17cde408',
 'model.py': '1d473b2433c4e2ddc82b014f614a5f0bb621259a4aaa9f41907b6114dd8338d9',
 'pipeline.py': 'be85003a210cae16b1e3c437401ff4da9142e72bdd6fd3f0848fb7ce35de7152',
 'reports.py': '6a54e92ee8298a89d0b405f5003a26e627458b47ecb047807e9f43459e194466',
 'rollout_metrics.py': '067c496e2a3424bffb685ccfb973b2d9b8eafab89188957afe9390a634a31412',
 'train.py': '0d0790f8b9597f353934891f745311e0d50176f3a5775dc95035fffc2f504382',
 'util.py': 'ff6e4faeecc7661314310141d1b7a2838e3541e8a9557862e6f7bf9bbac8494b',
 'vision.py': 'ad59098d06a81615f93715ddd1f724c5fb3a4cfa1ae68488811e709c69065977'}


PAPER_RUN_SOURCE = {'__init__.py': '57d8eb052a6ebcb027401e8566b077aeeeb1459677951de7be2544fd62c82c51',
 'assets.py': '68b5b5e97443aef648fac27c7f659ba3f31a5d2ffa3ac3a909c9a521625cff54',
 'batching.py': '8ba6533a19422625879e07e5a5a361a94106ca4d737fc8127d4144b9756458bb',
 'checkpoint_compatibility.py': 'b918b845afbefb0e6850aa3c66940b5a4f0a8ed93bfb7624710cc376d4a66fc4',
 'closeout.py': '6f34ede64bfdbccf2a476ba5da3a1be96f8f67aff102574f4960b4e9a985bc18',
 'config.py': 'd8adb44cd44159d599050e0ca40d2fb4200ddd1249023479f454183e3971e9cb',
 'data.py': '13e5e33a2c18ef7c675756a2586593c360e8ef8eeddc130a50f0a15cf8f23bcf',
 'evaluate.py': '502f45012b72afaf75390d582d24c3ecc81ce7fd31c74b53beb3ca33abaf10cb',
 'inference.py': 'c0c38483bd55539dc6ae0d5240a6e1eb8bb3747e6be7710e209cc56e17cde408',
 'model.py': '1d78391453de3fa62f8a8612ecc639c8744361e77c34d403ec3c2c8bc10707b0',
 'pipeline.py': 'be85003a210cae16b1e3c437401ff4da9142e72bdd6fd3f0848fb7ce35de7152',
 'reports.py': '6a54e92ee8298a89d0b405f5003a26e627458b47ecb047807e9f43459e194466',
 'rollout_metrics.py': '067c496e2a3424bffb685ccfb973b2d9b8eafab89188957afe9390a634a31412',
 'train.py': '172b0afb2634eba18a07197fb77a54dce2fc951b712765d773cd8ebb2104d50b',
 'util.py': 'c5cb96796ee1a9f2b6ec541dc42d677bbc7a2af692f4ed43628de5b34f40475b',
 'vision.py': '4e37e549c3cae6aa8e97db73aa49b12463451f86c206f63f29d2eaa81f092d51'}


def source_matches(saved, current):
    if saved == current:
        return True
    if saved != PAPER_RUN_SOURCE:
        return False

    from .config import digest

    files = {path: checksum for path, checksum in current.items()
             if path != "checkpoint_compatibility.py"}
    return digest(files) == RELEASE_RUNTIME_SHA256


def run_identity_matches(saved, current):
    return source_matches(saved.get("source"), current["source"]) and (
        {**saved, "source": current["source"]} == current
    )


RELEASE_RUNTIME_SHA256 = "fa2f3e1401fe9f40bfacc9096591fca9fb0a6926448db14fd2b498671ee68643"
