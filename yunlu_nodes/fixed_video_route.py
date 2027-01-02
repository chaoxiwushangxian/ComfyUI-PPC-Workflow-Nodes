"""Expand an approved video plan without accepting arbitrary node definitions."""

import hashlib
import json
import math
import re


_SCOPED_REDUCED_CONTROL_SHA256 = "cdefb0fff4fa2f6210830253126f68b468f4d8d0766f10e069571b27448b30f9"
_SCOPED_CONCISE_SHA256 = "0f2bd1f0c625b93e6a0c910f523693822ca093bb0d2ac5e902e516ba549ecc07"
_SCOPED_EXTERIOR_ACTION_SHA256 = "ac03921539866859482a79cef01f2768a601d32b72d723d65f536076197dcee7"
_SCOPED_CLOCK_GATE_SHA256 = "4977e8e1a425f5afd08586a86c4344adbbd990b8663708faddc060ff939006fe"
_SCOPED_NARRATION_GATE_SHA256 = "a7aca0e4e94e30db9857895445a8c7ae125d84f222df944a2ce09a9313867c26"
_SCOPED_NARRATION_VIEW_SHA256 = "5bfacebcb1ba0cf92bffbcfd2bcef3333b6999c36fe69db095728c65f3223a05"
_SCOPED_RETURN_REFERENCE_SHA256 = "a5042b7a6866c6cd7b3d843d233497c7a70daa40312427e93064e5dadb7874b4"
_SCOPED_OUTPUT_BOUNDARY_SHA256 = "76301f9a8350ffbdcb97ac548a1c890535acb16587beac0a267c10ebe68a20a5"
_SCOPED_INPUT_ROUTES_SHA256 = "aaa8e135691bbbee6a845a32cd18f312c093429fee013ffad04ca7575f9ec74c"
_EARLY_SCENE_GATE_SHA256 = "8a08753455164aa7bed6f446a39344871b681275de8331fae864f5c533caf10d"
_SHARED_PREPARATION_SHA256 = "3ba17f1b02060bccdbb62a8cd48e07470602a59c261b91431ec37ca5323cbde5"
_COMPACT_FALLBACK_SHA256 = "16b6593f440a1ffb5e3518d812bfd7e18fc28c9d7fd5e7764377a3c3ca91c93c"
_CHECKED_PRESENTATION_SHA256 = "5874f9622af74bb73cd086b6944a14fc41c8d64ffb7af3b6a4bddb85e416cc9b"
_BATCHED_ORIGINAL_SHA256 = "68110460d087991ad5385bcc61fd8b7e04562937b6a6816df49af290e29e7308"
_BOUNDED_ORIGINAL_SHA256 = "2f0e4de4a4a460076a158f0cb5bb42c99dba92264c6a254a99dbc621b85bfef4"
_NATIVE_TAKE_SHA256 = "6435da56ed4d4c1def9843a98e50e4c0f38044352b11c4648fd3bec3ebf0379d"
_CARRIED_SCENE_PAIR_SHA256 = "8b0002287f97a92306c54ae84f6175860ff262ab52fd4e2b20715b73c74d184f"
_QUIET_SCENE_PAIR_SHA256 = "2e17e233f6b2b914b8a6a25fd97a9579a86e1a5da072f2bc1607203e6485fdc6"
_PRODUCT_SCOPE_PAIR_SHA256 = "d40621efa745ea732c522746318245a46c49965ee1017255c0294c9d48ff5976"
_OUTSIDE_TRIPLE_PAIR_SHA256 = "30eaa3fcc82e6b68a110eb3685a8d8ce5e4885c4664d5dd4a8d8090a17cf8393"
_LEAN_ORDINARY_PAIR_SHA256 = "7fe8d96c73a518bf886ed17cbfa2c0e95347c124efec7247b73a55c3cbd562b1"
_DIRECT_SELECTION_PAIR_SHA256 = "361bcf97671f038418784951bb4b41606cb0bb5ee3790b267e73bdc94332ff4b"
_COMPACT_SELECTION_PAIR_SHA256 = "605057a1da8dbe93d8b6d5c65b8bf8215b2e7a5900def0957bd8f5e714727276"
_CONTACT_FRAMING_PAIR_SHA256 = "954ab016f04f811222e1da5143ccccfbcc67bab917d9241878b7322cf28a72f6"
_SCOPED_FRAMING_PAIR_SHA256 = "c3528ee7e549d0f3e937baffa1899dcef995c987a1b8b46d2f47224694e0ac06"
_COMPACT_WINDOW_PAIR_SHA256 = "417e30e44f2d2ed8e50ae3cccc91278ea4df001053eedd1e4872e91862eabbe1"
_ISOLATED_EARLY_PAIR_SHA256 = "c08121e5199129845601372b6585efcebb6d9e8e6bba52834af0a6eafc480863"
_EARLY_PAIR_ANCHORED_SHA256 = "dd73bec1408712cdbefe66f7ea05a1f58ecc0e818611f6b07dffe824b26d2115"
_EARLY_PAIR_SUMMARY_SHA256 = "b0443d3fe1aa9352684359788af7a768bf7c7488e033bead7825d46fa69763eb"
_EARLY_PAIR_SHA256 = "e06bd414e6858a9307dc0f55b6962885e6ef2d9e081fced6c0ea1a7bf3a1d2b6"
_ISOLATED_FLOOR_SHA256 = "5a45dbc7f96a72566192da8863f028b6fac43aa335ba9e50f422d7bb33ed2a4d"
_UNOCCUPIED_SCENE_SHA256 = "9ee35dd10feeaca1b9469c0093ea7f14317ee16a90e432c149927c59356c8ce8"
_AMBIENCE_BRANCH_SHA256 = "34b1049a59440ede6263127510bb1da1eb87abb29292597ff5a7c6294d8d1a77"
_INVARIANT_BRANCH_SHA256 = "0eb3e9510211748d7db50fc8106cfbbf06d84adba1ae75717fbf84f334b98c8d"
_CHECKED_SEQUENCE_SHA256 = "ac3beaf994743baac510e1518987a4382a72d3849682820dc23981782c34a258"
_STRICT_JOIN_DEVICE_SHA256 = "969273bce375f6fb750704c868eb0a517c0ab41dccff7e2be24db7fda02f0409"
_JOIN_CONTEXT_RELEASE_SHA256 = "c1b00ad43501c9be67ad3ea04171c340c825f2e8fa3f82f413c4f14db553a13e"
_SCOPED_RETURN_AUDIO_SHA256 = "1be0b1ffd636b212ab0eae6d170539168587cc05ee000135b1ebf6d95240d40b"
_SECONDARY_REFERENCE_BATCH_SHA256 = "ff2838801e8c0f21fd5f6d73af3cb267cc0f70b0d21e8adfd18d4b50ca62c321"
_MIX_PREDICATE_PLAN_SHA256 = "347fc221167f3b4ec1117fe48da275ad26f51808edb5239010d21753b4fbecc2"
_MIX_SCOPE_PLAN_SHA256 = "5dcb62d7016f01e35e358a92dcc9599f4aa30af02808ae10f0c72bd7a133cba8"
_FRAMING_PLAN_SHA256 = "caa210278dc5452166bb346083fd23957196f3ef472a034dff15fea62065b69c"
_BOUND_MOTION_SHA256 = "7aa120c8c8283fd6e233e13e50757e75ac631d9b5caaf9f81efa9e703a295c27"
_MULTI_SEQUENCE_SHA256 = "096a8bd9af9880256496d9a4730413832769e8eec063b1c9f6d07f5817023c53"
_SPOKEN_CLOCK_SHA256 = "f70c96a2444b44edf32bf37a192c0ce54810cc1401f298d8533f211b0a5f36c1"
_VOICE_REENTRY_SHA256 = "977f9d84c99504965a1e2296e4987f71bab7f404d3de1ddb2eaa12a77e742ce6"
_ROUTE_PRUNED_SHA256 = "e6b5429872f08cb05999cd9e95037c278df7613669f41e3de26fb950f9ecce48"
_BOUND_SOURCE_SHA256 = "61bf704506c623083d83278114d0fe65841704c28ea99b49eed3624e610587ba"
_STAGED_JOIN_SHA256 = "e19299f04aeb12333f3fc274fe91762aa56ed45abd951731ca855825299be942"
_JOIN_TRIAL_SHA256 = "01b5c8d3cf7302038ce8708e42450935e096dad95f3bb820c6b5a2f3f2472769"
_SPEECH_GUARD_SHA256 = "69410effb948a2ed3a0a7e10bf4486ad0bb9df7642d006e49599491a2ceb8815"
_GROUPED_INPUT_SHA256 = "33011988844f621051b2afad979adfabcd7a1633d47df8eb042408451937e274"
_BOUND_MULTISHOT_INPUT_SHA256 = "68999e771cbb42a8efa99828a3e4afa5d8a3bdba9a6fa43f6fea80e39c1e578e"
_BOUND_SINGLE_STILL_SHA256 = "f90c8701ae024f26e36aff4dbc1b8f4f90c361e3dee1d892ff7fc479ce1ad3f2"
_BOUND_STATIC_PATHS_SHA256 = "ac0aef476c13855c0f0755744d2bf2d870c1dc4e1144de07534d6bcdaa177dca"
_BOUND_PRUNED_HOLD_SHA256 = "ce831bbc65dd2b4907af9ea84a1ce792afb744d7a96121d4c8acb46e62422a8d"
_BOUND_HOLD_DELTA_SHA256 = "8b17bba80e149ec98a8ca297675f6d7396511e0257a8bc0fe7e489767991a3c9"
_BOUND_BOTH_GUARDS_SHA256 = "1d3d6fdcdfa2e72c5fc57cd0385b063598402d01afa450a2d89a84b3590cb48f"
_BOUND_SCOPED_SHOTS_SHA256 = "5a2359690e7b5bd18178c1f6ed9daad7b3f6e21d847a06443de048331443ea79"
_BOUND_PROTECTED_SOURCE_SHA256 = "7a60f8af30d11eb302077ccbeeec32f1ce0dbb2fbacff988249e4f985f74637d"
_BOUND_SINGLE_SOURCE_SHA256 = "bf23aa224eda12f149c7d970ae2dcfad68b737df3011b0b36d9a711ffc38df7f"
_PLAN_SHA256 = "e8b75a262a392c41b0edca7a09940e6c80ab2f1e5ccf00d39ce76145134977d1"
_BOUND2154_SHA256 = "0561ba80631708da9474bcda3a0126a4f8b1ca9c8197bf32497432dbfd0d76a8"
_RELEASE2153_SHA256 = "64ccc222b77e4446f52d362f03e8ac76ee4689e51747a79fa7b681b06933db7d"
_PASS2152_SHA256 = "6743737d353a2707092b2620cb38a6bdae58e082173f01f9e8775074f2e7da32"
_FIELDS2148_SHA256 = "14ad02a8e7744b5b3f08ed96aa74cb82449ec5bbcf6f4d90b5e8493924c2b395"
_TAIL_TEXTURE2146_SHA256 = "0f69271c395f4011a427e13c4ba3b4d8c54c3c4e507d22637ea30c499a6dd53c"
_PAIR_EDGE2141_SHA256 = "cf0fa7e556a1143846c1d29fb54ad59d3879ec2659709a008484456aee36ec61"
_VOICE_TYPED_SLOTS_SHA256 = "bfda5d98721971d7fcedcc6b679f07ffe48d37cdf02424503811295b69f66c4d"
_VOICE2133_SHA256 = "1e60e19734706bf8cca08b5f39df93ead40eaf2c1b9e057e2ce6fa1b4d824f39"
_REUSE2130_SHA256 = "55b209e3e010b1d4aeaadec0d7cf1f4467fcee5a4808977daa49ba8144d8f5ed"
_BOTH2125_SHA256 = "fe653edb760d2f08848a4ebdc86504b7497c071b47e9badd357eb890f2acb31c"
_LAYERS2123_SHA256 = "e4af1a5b4cbf404cc268ca3f04a1a56961a6f87cba5f7aad00dec252472e09d7"
_EARLY2121_SHA256 = "77c85b8e615f7f556275967be9866aa93a23f4a20101f113ae82692a4c8f54c9"
_FIRST2116_SHA256 = "0f9b4d7e306ecdec99afb57b05585a6c23c8eee68e4b64315b835f2c34870290"
_FIRST2414_SHA256 = "c5c37b21b39ac2a66c1b3bfc7558cd9605e23b2cdb172f93fbd1365f43c76622"
_FIRST2424_SHA256 = "c2416bedd9ce03e23ab225e02087b06b396c2ef00b12c293fca72d7f20a2e2d6"
_FIRST2426_SHA256 = "0d7b4e837fe9e1884211b6b02f0f38affe91b3987e11be290f278459e95f7400"
_FIRST2430_SHA256 = "7b1596cc40fca9debe6acc9154971f557b1b23cc00f494e53177b51ed372504d"
_FIRST2434_SHA256 = "365a277829939ed332c2967e7b38b4211030803527143c2cb32ae3427656902b"
_FIRST2438_SHA256 = "eab767eb024e6a02fb8fac0fcc50bf7e318daf2596a712269a0a2075cba8215c"
_FIRST2453_SHA256 = "c2fd737eaa49eda319b79c39be475cbfd0b31fe818615e8f28f2c3fb1d373ec4"
_FIRST2464_SHA256 = "43f8c27ccbc4095f9f782d0a2f2fc949eea8028a8b3ea09de05ad3d4a9e54d2a"
_FIRST2470_SHA256 = "154ec37bed60462b1969bdb89e97466aee32a01cf1da017ed3fdbadda9e89de4"
_FIRST2479_SHA256 = "f377fd463f1435cae85e85284789d491e660e7b5b56f557b7aea59c428d2c007"
_COMPACT_SHA256 = "955ab89a8a7b354b0e144b7f6ae171a4a33d2c07cf9c6a944b777e50939f569c"
_INVENTORY_SHA256 = "280e65432dd086142b245a132bbc814d7864805302eb1d8b053f3ba14eb855af"
_CONDITIONED_SHA256 = "3eb8444b524fec09f957cd30f1a3c77dac2ff39af027c634767da35f97027860"


def _single_image(inventory):
    if type(inventory) is not str or len(inventory) > 53:
        return False
    flags = inventory.lower().split(",")
    if len(flags) != 9 or any(v not in ("true", "false", "0", "1") for v in flags):
        return False
    return sum(v in ("false", "0") for v in flags) <= 1


def _matches_form(tests, fields, prompt, text):
    # Conditions are constants in an approved plan. Never compile form text.
    for key, expected in tests["fixed"].items():
        if prompt[key]["inputs"][fields[key]] != expected:
            return False
    for key in tests["filled"]:
        value = prompt[key]["inputs"][fields[key]]
        if type(value) is not str or value.strip().lower() in ("", "none", "null"):
            return False
    return not any(re.search(p, text) for p in tests["exclude"]) and all(
        re.search(p, text) for p in tests["require"]
    )


_SEQUENCE_SCOPE_SHA256 = "521979ee4c5d7ccb2d9f4888f18738df93e3a1bc4a6b76787fb5e166d6382663"
_SEGMENT_SCOPE_SHA256 = "447bb77447b399d8a039f27a6055ac5ec38752ec9db6891151028cea6ace9d4f"
_GUIDE_SCOPE_SHA256 = "45523028bfe22112a700e809f75d8d923dc01ebde87e6223c656c15f86793030"
_SINGLE_FLASH_SHA256 = "2179c60dbe17bbc27c0258373d19abc497435fb3af7e8002209c8863133bd2cf"
_PAIR_FLASH_SHA256 = "4714d0b080248712ed751ff2a4971ea1367d372fe4c21cf456750626fc5dc9c9"
_LOOP_FLAG_SHA256 = "b72792ee3d24a8f654ae523fdffb6d88e08f90f69756bcc5becd1fed703fcdb4"
_FRAME_GUARD_SHA256 = "08c07100c972a5bba6b7f6a7cc62aa190763cfd02ffb688b1c7f2e2ff3767ca4"
_LATE_TIMING_SHA256 = "0d38a1c1f4480f061a6f0d93a3cd5eb2ba80d56b34a5da880e59608732be4786"
_SCENE_TIMING_SHA256 = "ed7a6ed81194f853ce2cf22ac384af246c384d717ee886c292d7293594151335"
_STILL_SHOT_SHA256 = "da2f3f1947bd8ad25da84d2f30f42acedd4e815c21be9c553a2f381a040f4789"
_DETAIL_FRAMING_SHA256 = "999981b6d14dc5139c5602488acfc4d1310369a349cf9b0f888cf4e4484c076d"
_RESOLVED_FLAGS_SHA256 = "d53e638ba1134b0efeb912436d56f8cd0f7454af0784ddd4cbc14f7637cf759b"
_BOTH_INTERIORS_SHA256 = "84a0b1e1607bb6ce008b1914123c5f7c8e7778fa8ddf1b68c5c6846c7b1a0756"
_LEAN_CONTINUE_SHA256 = "f958982c615136bc20626dbb624cd8c40e832e60631bbf3596484d3fa8057d70"
_DIRECT_PAIR_SHA256 = "5064819ef4670b888a5b179af0c015bda3294d785285e8568a73354d5cda299e"
_JOINT1981_SHA256 = "d21c6c9df65dce1b512639f76d250e7857fd9c5516463912e744e1871056478b"
_REFERENCE_TEXT_SHA256 = "d8804d6fa3466999f8753d7e7af0ccf8da3be54e6c28168ce656d30c7af37ed3"
_SELECTED_TIMING_SHA256 = "351880ce90694bc3a1d7266220488f7f899457cfbcaacf4cbead5cd422be3f0f"
_SUMMARY_LOOP_SHA256 = "c6d1bc053e78cc202fe98e9a258398b276dffb64401c1a962d059a1216163a0c"
_IDENTITY_LOOP_SHA256 = "91c54470c3ebfc3d82d218ce9e46a1aaf61c2349cf6c64430d9cd9a389d82107"
_GUARDED_LOOP_SHA256 = "30d257dcc3a3efb1f5f1edb0b3982263bd0f5e046a36219e08afed2c5e9e61cb"
_SHORT_WINDOWS_SHA256 = "8316f0756392d72609260eca373745152f010b7953dbcac2cae613e43ec8af42"
_CHAIN_SHA256 = "56cc8efd68559c00f79e38fb880974e1b9bd92ba97fbd367e9b41968dd19b7cb"
_SELECTION_SHA256 = "26921b512997c16ff16d3d9d6f896ef0771400ed70a1c379dcfd7eb75a0caf59"
_WINDOW_SHA256 = "0a9cea7f402c5f936f72874e54abd923c14146f4edb876ca58a02492f01abeba"
_DETACHED_SHA256 = "5f6159c1a936449e7e5ec9ff458290c896260d2017ee564d80b56dd96143834d"
_FRAME_SHA256 = "cdacb479c19eb983e107826e8898edbc1c12dabf9a337fac8b66a158cb1ded62"
_SCHEDULE_SHA256 = "e0627611dcdccf90b4e8feb8102e87c31319401e09259f48a4476b6bc14aa078"
_INTEGRATED_SHA256 = "47b5291ee628722af89f388af4a61a20e94862078bf65d643a86834c4b04dc1b"
_PACKED_SHA256 = "d2bc35b8d0020788a32121431fe0d5e43bed61452b0ffd0225c3ed2915f0dac6"
_PARTITION_SHA256 = "d2411cc3c1027278d2392eeaf7f06000162522fc8d496d0399bb4e11808e4171"
_PREPARED_SHA256 = "1ba8a0b54527d00439b803b367eabfc96663979077ed43599667bcb0397281b4"
_AUDIO_SCOPE_SHA256 = "32a33d43546730635b9cf55d83e17f3bcb235709c559c49a7d584b30b492b424"
_SEQUENCE_SHA256 = "efffd694bf83288afdf298973cef169c4bee0857b3525848b34535005a5743d1"
_ORDINARY_SHA256 = "68357dbe1fb413b508e87df31ac21413aef401ff16e22cb1040810df2e2b10eb"
_TEXT_SLOT_SHA256 = "157808ca0e684420c7c6d1fa17a6786daff2acc48f32a485bf1f3818e9b8dd87"
_FALLBACK_SLOT_SHA256 = "7915afcaed096a0d396a20a6099a55b457f2e60c73e0dc9463e99c8505cc5c09"
_PROTECTED_SLOT_SHA256 = "a2ea15969690bce80b7e2c0010ada8eed6efc80667ebdee3d6ce6475dd505938"
_SLOT_SHA256 = "5d6663d4abc84a98421b236493fc9e145d8881f43c6a5ad784b5f339b9a1a2bb"
_FORMAL18_TEST_SHA256 = "5608813e56dea3d430e4e2c538a0a20ce2163cbf7c232353b1ddd5be75fcc170"

def _check_outer(prompt, node_id, plan, spec):
    clean = {}
    for key, node in prompt.items():
        args = dict(node["inputs"])
        if key in spec["fields"]:
            field = spec["fields"][key]
            value = args[field]
            if field == "index":
                if type(value) is not int or "value" + str(value) not in args:
                    raise ValueError("Invalid menu selection")
            elif field == "value" and node["class_type"] != "PrimitiveStringMultiline":
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid duration")
            elif type(value) is not str:
                raise ValueError("Invalid form input")
            args[field] = None
        if key == node_id:
            if args["plan"] != plan:
                raise ValueError("Plan input mismatch")
            args["plan"] = ""
        clean[key] = [node["class_type"], args]
    data = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(data.encode()).hexdigest() != spec["outer"]:
        raise ValueError("Unexpected exterior graph")


class PPCFixedVideoRoute:
    DESCRIPTION = (
        "Fixed video plan with inventory and approved form conditions. "
        "Scoped reduced control (metadata) " + _SCOPED_REDUCED_CONTROL_SHA256 + ". "
        "Scoped concise (metadata) " + _SCOPED_CONCISE_SHA256 + ". "
        "Scoped exterior action (metadata) " + _SCOPED_EXTERIOR_ACTION_SHA256 + ". "
        "Scoped clock gate (metadata) " + _SCOPED_CLOCK_GATE_SHA256 + ". "
        "Scoped narration gate (metadata) " + _SCOPED_NARRATION_GATE_SHA256 + ". "
        "Scoped narration view (metadata) " + _SCOPED_NARRATION_VIEW_SHA256 + ". "
        "Scoped return reference (metadata) " + _SCOPED_RETURN_REFERENCE_SHA256 + ". "
        "Scoped output boundary (metadata) " + _SCOPED_OUTPUT_BOUNDARY_SHA256 + ". "
        "Scoped input routes (metadata) " + _SCOPED_INPUT_ROUTES_SHA256 + ". "
        "Scene gate plan (metadata) " + _EARLY_SCENE_GATE_SHA256 + ". "
        "Recent plan IDs (partial, catalog only): "
        + " ".join((_EARLY_PAIR_ANCHORED_SHA256, _ISOLATED_EARLY_PAIR_SHA256,
                    _COMPACT_WINDOW_PAIR_SHA256, _SCOPED_FRAMING_PAIR_SHA256,
                    _CONTACT_FRAMING_PAIR_SHA256, _COMPACT_SELECTION_PAIR_SHA256,
                    _DIRECT_SELECTION_PAIR_SHA256, _LEAN_ORDINARY_PAIR_SHA256, _OUTSIDE_TRIPLE_PAIR_SHA256, _PRODUCT_SCOPE_PAIR_SHA256, _QUIET_SCENE_PAIR_SHA256, _CARRIED_SCENE_PAIR_SHA256))
    )
    CATEGORY = "PPC/Video"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "assemble"

    @classmethod
    def INPUT_TYPES(cls):
        required = {"plan": ("STRING", {"multiline": True})}
        for i in range(6):
            required[f"flag{i}"] = ("BOOLEAN", {"forceInput": True})
        return {
            "required": required,
            "optional": {"inventory": ("STRING", {"forceInput": True}), "continuous_dialogue": ("BOOLEAN", {"forceInput": True})},
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def assemble(self, plan, prompt, unique_id, inventory=None, continuous_dialogue=None, **flags):
        digest = hashlib.sha256(plan.encode()).hexdigest() if type(plan) is str else None
        if digest != _SCOPED_REDUCED_CONTROL_SHA256 and digest != _SCOPED_CONCISE_SHA256 and digest != _SCOPED_EXTERIOR_ACTION_SHA256 and digest != _SCOPED_CLOCK_GATE_SHA256 and digest != _SCOPED_NARRATION_GATE_SHA256 and digest != _SCOPED_NARRATION_VIEW_SHA256 and digest != _SCOPED_RETURN_REFERENCE_SHA256 and digest != _SCOPED_OUTPUT_BOUNDARY_SHA256 and digest != _SCOPED_INPUT_ROUTES_SHA256 and digest != _EARLY_SCENE_GATE_SHA256 and digest != _SHARED_PREPARATION_SHA256 and digest != _COMPACT_FALLBACK_SHA256 and digest != _CHECKED_PRESENTATION_SHA256 and digest != _BATCHED_ORIGINAL_SHA256 and digest != _BOUNDED_ORIGINAL_SHA256 and digest != _NATIVE_TAKE_SHA256 and digest != _CARRIED_SCENE_PAIR_SHA256 and digest != _QUIET_SCENE_PAIR_SHA256 and digest != _PRODUCT_SCOPE_PAIR_SHA256 and digest != _OUTSIDE_TRIPLE_PAIR_SHA256 and digest != _LEAN_ORDINARY_PAIR_SHA256 and digest != _DIRECT_SELECTION_PAIR_SHA256 and digest != _COMPACT_SELECTION_PAIR_SHA256 and digest != _CONTACT_FRAMING_PAIR_SHA256 and digest != _SCOPED_FRAMING_PAIR_SHA256 and digest != _COMPACT_WINDOW_PAIR_SHA256 and digest != _ISOLATED_EARLY_PAIR_SHA256 and digest != _EARLY_PAIR_ANCHORED_SHA256 and digest != _EARLY_PAIR_SUMMARY_SHA256 and digest != _EARLY_PAIR_SHA256 and digest != _ISOLATED_FLOOR_SHA256 and digest != _UNOCCUPIED_SCENE_SHA256 and digest != _AMBIENCE_BRANCH_SHA256 and digest != _INVARIANT_BRANCH_SHA256 and digest != _CHECKED_SEQUENCE_SHA256 and digest != _STRICT_JOIN_DEVICE_SHA256 and digest != _JOIN_CONTEXT_RELEASE_SHA256 and digest != _SCOPED_RETURN_AUDIO_SHA256 and digest != _SECONDARY_REFERENCE_BATCH_SHA256 and digest != _MIX_PREDICATE_PLAN_SHA256 and digest != _MIX_SCOPE_PLAN_SHA256 and digest != _FRAMING_PLAN_SHA256 and digest != _BOUND_MOTION_SHA256 and digest != _MULTI_SEQUENCE_SHA256 and digest != _SPOKEN_CLOCK_SHA256 and digest != _VOICE_REENTRY_SHA256 and digest != _ROUTE_PRUNED_SHA256 and digest != _BOUND_SOURCE_SHA256 and digest != _STAGED_JOIN_SHA256 and digest != _JOIN_TRIAL_SHA256 and digest != _SPEECH_GUARD_SHA256 and digest != _GROUPED_INPUT_SHA256 and digest != _BOUND_MULTISHOT_INPUT_SHA256 and digest != _BOUND_SINGLE_STILL_SHA256 and digest != _BOUND_STATIC_PATHS_SHA256 and digest != _BOUND_PRUNED_HOLD_SHA256 and digest not in (_BOUND_HOLD_DELTA_SHA256, _BOUND_BOTH_GUARDS_SHA256, _BOUND_SCOPED_SHOTS_SHA256, _BOUND_PROTECTED_SOURCE_SHA256, _BOUND_SINGLE_SOURCE_SHA256, _PLAN_SHA256, _COMPACT_SHA256, _FIRST2479_SHA256, _FIRST2470_SHA256, _FIRST2464_SHA256, _FIRST2453_SHA256, _FIRST2438_SHA256, _FIRST2434_SHA256, _FIRST2430_SHA256, _FIRST2426_SHA256, _FIRST2424_SHA256, _FIRST2414_SHA256, _FIRST2116_SHA256, _EARLY2121_SHA256, _LAYERS2123_SHA256, _BOTH2125_SHA256, _REUSE2130_SHA256, _VOICE2133_SHA256, _VOICE_TYPED_SLOTS_SHA256, _PAIR_EDGE2141_SHA256, _TAIL_TEXTURE2146_SHA256, _FIELDS2148_SHA256, _PASS2152_SHA256, _RELEASE2153_SHA256, _BOUND2154_SHA256, _FORMAL18_TEST_SHA256, _SLOT_SHA256, _PROTECTED_SLOT_SHA256, _FALLBACK_SLOT_SHA256, _TEXT_SLOT_SHA256, _ORDINARY_SHA256, _SEQUENCE_SHA256, _AUDIO_SCOPE_SHA256, _PREPARED_SHA256, _PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256, _INVENTORY_SHA256, _CONDITIONED_SHA256):
            raise ValueError("Unrecognized video plan")
        spec = json.loads(plan)
        _check_outer(prompt, unique_id, plan, spec)
        values = [flags.get(f"flag{i}") for i in range(6)]
        if len(flags) != 6 or any(type(v) is not bool for v in values):
            raise ValueError("Non-boolean route")
        selector = "".join("1" if v else "0" for v in values)
        route = spec["routes"].get(selector)
        if digest == _EARLY_SCENE_GATE_SHA256:
            if selector not in ("000000", "000010") or continuous_dialogue is not None:
                raise ValueError("Unexpected scene controls")
            if _ordinary_entry(spec, prompt):
                return _expand_part(spec, "routes", selector, prompt)
            if selector == "000000":
                # Direct route uses neither the continuation nor its synthetic context input.
                marker = spec["partition"]["context"]
                route = {**route, "order": [key for key in route["order"] if key != marker]}
            else:
                route = None
        if digest in (_SHARED_PREPARATION_SHA256, _COMPACT_FALLBACK_SHA256, _CHECKED_PRESENTATION_SHA256, _BATCHED_ORIGINAL_SHA256, _BOUNDED_ORIGINAL_SHA256):
            if selector != "000000" or continuous_dialogue is not None:
                raise ValueError("Unexpected original controls")
            if _ordinary_entry(spec, prompt):
                return _expand_part(spec, "routes", selector, prompt)
            route = None
        if digest in (_OUTSIDE_TRIPLE_PAIR_SHA256, _PRODUCT_SCOPE_PAIR_SHA256, _QUIET_SCENE_PAIR_SHA256, _CARRIED_SCENE_PAIR_SHA256) and selector == "000000":
            # The two guarded paths both require a third authored shot
            # marker and exclude a fourth. Use the same Unicode case rules.
            # Preserve the complete parent route for uncertain inputs.
            text = prompt["232"]["inputs"][spec["fields"]["232"]]
            if (type(text) is str and 0 < len(text) <= 160000 and text.strip()
                    and (not re.search(r"\[Shot 3\]", text, re.I)
                         or re.search(r"\[Shot 4\]", text, re.I))):
                route = spec["outside_triple"]
        if digest in (_COMPACT_SHA256, _FIRST2479_SHA256, _FIRST2470_SHA256, _FIRST2464_SHA256, _FIRST2453_SHA256, _FIRST2438_SHA256, _FIRST2434_SHA256, _FIRST2430_SHA256, _FIRST2426_SHA256, _FIRST2424_SHA256, _FIRST2414_SHA256, _FIRST2116_SHA256, _EARLY2121_SHA256, _LAYERS2123_SHA256, _BOTH2125_SHA256, _REUSE2130_SHA256, _VOICE2133_SHA256, _VOICE_TYPED_SLOTS_SHA256, _PAIR_EDGE2141_SHA256, _TAIL_TEXTURE2146_SHA256, _FIELDS2148_SHA256, _PASS2152_SHA256, _RELEASE2153_SHA256, _BOUND2154_SHA256, _FORMAL18_TEST_SHA256, _SLOT_SHA256, _PROTECTED_SLOT_SHA256, _FALLBACK_SLOT_SHA256, _TEXT_SLOT_SHA256, _ORDINARY_SHA256, _SEQUENCE_SHA256, _AUDIO_SCOPE_SHA256, _PREPARED_SHA256, _PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256, _INVENTORY_SHA256, _CONDITIONED_SHA256):
            text, = (
                prompt[key]["inputs"][field]
                for key, field in spec["fields"].items()
                if prompt[key]["class_type"] == "PrimitiveStringMultiline"
            )
            if not text.strip() or len(text) > (16000 if digest in (_FIRST2414_SHA256, _FIRST2424_SHA256, _FIRST2426_SHA256, _FIRST2430_SHA256, _FIRST2434_SHA256, _FIRST2438_SHA256, _FIRST2453_SHA256, _FIRST2464_SHA256, _FIRST2470_SHA256, _FIRST2479_SHA256) else 32000):
                route = None
        if digest in (_ORDINARY_SHA256, _SEQUENCE_SHA256, _AUDIO_SCOPE_SHA256, _PREPARED_SHA256, _PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256) and route and continuous_dialogue is False:
            route = spec["ordinary"][selector]
        if (digest in (_PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256) and route
                and selector in spec["partition"]["selectors"]):
            section = "ordinary" if continuous_dialogue is False else "routes"
            return _expand_part(spec, section, selector, prompt)
        # This plan has one route table and no ordinary or packed override.
        # Resolve both immutable strings from the selected branch before the loop.
        if digest in (_CHECKED_SEQUENCE_SHA256, _STRICT_JOIN_DEVICE_SHA256, _JOIN_CONTEXT_RELEASE_SHA256, _SCOPED_RETURN_AUDIO_SHA256, _SECONDARY_REFERENCE_BATCH_SHA256, _MIX_PREDICATE_PLAN_SHA256, _MIX_SCOPE_PLAN_SHA256, _FRAMING_PLAN_SHA256, _BOUND_MOTION_SHA256, _MULTI_SEQUENCE_SHA256, _SPOKEN_CLOCK_SHA256, _VOICE_REENTRY_SHA256, _ROUTE_PRUNED_SHA256, _BOUND_SOURCE_SHA256, _STAGED_JOIN_SHA256) and route:
            return _expand_part(spec, "routes", selector, prompt)
        records = spec["base"]
        if digest == _NATIVE_TAKE_SHA256:
            if selector != "000000" or continuous_dialogue is not None:
                raise ValueError("Unexpected video route inputs")
            native = _select_native_take(spec, prompt, inventory)
            if native is not None:
                records = native
                spec["default"] = spec["native_end"]
        if digest in (_GROUPED_INPUT_SHA256, _SPEECH_GUARD_SHA256, _JOIN_TRIAL_SHA256) and route:
            records.update(route.get("extra", {}))
        if digest in (_INVENTORY_SHA256, _CONDITIONED_SHA256) and route and _single_image(inventory):
            route = spec["single"].get(selector, route)
            if digest == _CONDITIONED_SHA256:
                case = spec["conditioned"].get(selector)
                if (
                    case
                    and inventory.split(",")[0].lower() in ("false", "0")
                    and _matches_form(case["tests"], spec["fields"], prompt, text)
                ):
                    route = case["choice"]
            records.update(route.get("extra", {}))
        if digest in (_SLOT_SHA256, _PROTECTED_SLOT_SHA256, _FALLBACK_SLOT_SHA256, _TEXT_SLOT_SHA256, _ORDINARY_SHA256, _SEQUENCE_SHA256, _AUDIO_SCOPE_SHA256, _PREPARED_SHA256, _PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256) and route:
            records.update(route.get("extra", {}))

        selected_hold = digest in (_BOUND_PRUNED_HOLD_SHA256, _BOUND_HOLD_DELTA_SHA256) and selector == "110000"
        if selected_hold or (digest in (_BOUND_PRUNED_HOLD_SHA256, _BOUND_HOLD_DELTA_SHA256, _BOUND_SINGLE_SOURCE_SHA256, _BOUND_PROTECTED_SOURCE_SHA256, _BOUND_SCOPED_SHOTS_SHA256, _BOUND_BOTH_GUARDS_SHA256) and selector == "000000"):
            fields = spec["fields"]
            text = prompt["232"]["inputs"][fields["232"]]
            duration = prompt["132"]["inputs"][fields["132"]]
            if (0 < duration <= 120 and 0 < len(text) <= 16000
                    and _matches_form(spec["tests"], fields, prompt, text)):
                records = spec["fast"]
                records["990021"][1]["index"] = prompt["990021"]["inputs"]["index"]
                spec["default"] = spec["fast_end"]
                if selected_hold:
                    if digest == _BOUND_PRUNED_HOLD_SHA256:
                        for key in spec["hold_remove"]:
                            del records[key]
                    records.update(spec["hold_delta"])
                    spec["default"] = spec["hold_end"]
        keys = route["order"] if route else list(records)
        edits = route["links"] if route else {}
        end, port = route["end"] if route else spec["default"]
        from comfy_execution.graph_utils import GraphBuilder, is_link

        graph = GraphBuilder()
        nodes = {k: graph.node(records[k][0], id=k) for k in keys}
        for k, node in nodes.items():
            params = records[k][1]
            params.update(edits.get(k, {}))
            for name, value in params.items():
                if is_link(value):
                    source, index = value
                    if source in nodes:
                        value = nodes[source].out(index)
                    elif source not in prompt:
                        raise ValueError("Unresolved link")
                node.set_input(name, value)
        return {"expand": graph.finalize(), "result": (nodes[end].out(port),)}


def _selected_boundary(spec, selector):
    boundary = spec["partition"]
    motion = boundary.get("selected_motion", {}).get(selector)
    if motion is not None:
        boundary = dict(boundary, motion_index=motion)
    reference = boundary.get("selected_reference", {}).get(selector)
    if reference is not None:
        boundary = dict(boundary, reference_text=reference)
    timing = boundary.get("selected_timing", {}).get(selector)
    return boundary if timing is None else dict(boundary, timing=timing)


def _expand_part(spec, section, selector, prompt, captured=None):
    from comfy_execution.graph_utils import GraphBuilder, is_link

    boundary = _selected_boundary(spec, selector)
    route = spec[section][selector]
    records = {**spec["base"], **route.get("extra", {})}
    args = {k: {**records[k][1], **route["links"].get(k, {})} for k in route["order"]}
    anchors = (boundary["timing"], boundary["context"])
    upstream = set()
    pending = list(anchors)
    while pending:
        key = pending.pop()
        if key in upstream:
            continue
        upstream.add(key)
        pending.extend(v[0] for v in args[key].values() if is_link(v) and v[0] in args)
    end, port = route["end"]
    if end in upstream or len(set(anchors)) != 2:
        raise ValueError("Invalid partition")
    first = captured is None
    graph = GraphBuilder()
    nodes = {k: graph.node(records[k][0], id=k) for k in args if (k in upstream) == first}
    for key, node in nodes.items():
        for field, value in args[key].items():
            if is_link(value):
                source, index = value
                if source in nodes:
                    value = nodes[source].out(index)
                elif not first and source in upstream:
                    prefix, values = captured
                    if source in values:
                        if index != 0:
                            raise ValueError("Unexpected text output")
                        value = values[source]
                    else:
                        value = [prefix + source, index]
                elif not first and source == boundary.get("reference_text"):
                    if index != 0 or source not in prompt:
                        raise ValueError("Invalid reference output")
                    value = captured[1][source]
                elif not first and source == boundary.get("motion_index"):
                    if index != 0 or source not in prompt:
                        raise ValueError("Invalid motion output")
                    value = captured[1][source]
                elif source not in prompt:
                    raise ValueError("Unresolved external input")
            node.set_input(field, value)
    if first:
        child = graph.node("PPCFixedVideoContinuation", id=boundary["child"])
        child.set_input("timing", nodes[anchors[0]].out(0))
        child.set_input("context", nodes[anchors[1]].out(0))
        if "reference_text" in boundary:
            key = boundary["reference_text"]
            if key not in prompt or key in args:
                raise ValueError("Invalid reference source")
            child.set_input("reference_text", [key, 0])
        if "motion_index" in boundary:
            key = boundary["motion_index"]
            if key not in prompt or key in args:
                raise ValueError("Invalid motion source")
            child.set_input("motion_index", [key, 0])
        child.set_input("section", section)
        child.set_input("selector", selector)
        output = child.out(0)
    else:
        output = nodes[end].out(port)
    return {"expand": graph.finalize(), "result": (output,)}



def _multiple_shots(timing):
    """Only fold text chains for a complete multi-shot frame schedule."""
    def unique(items):
        data = dict(items)
        if len(items) != len(data):
            raise ValueError("Duplicate field")
        return data

    def invalid_number(value):
        raise ValueError(value)

    try:
        if type(timing) is not str or len(timing) > 4_000_000:
            return False
        plan = json.loads(timing, object_pairs_hook=unique, parse_constant=invalid_number)
        if (type(plan) is not dict or plan.get("schema") != "rh-native-plan-v1"
                or plan.get("mode") not in ("with_voice", "without_voice")):
            return False
        count = plan.get("count")
        parts = plan.get("segments")
        length = plan.get("output_frames")
        if (type(count) is not int or type(parts) is not list or not 2 <= count == len(parts) <= 120
                or type(length) is not int or not 1 <= length <= 2880):
            return False
        cursor, shot = 0, -1
        for index, part in enumerate(parts):
            if type(part) is not dict or any(type(part.get(key)) is not int for key in (
                    "shot", "segment_index", "output_start", "keep_count", "model_frames")):
                return False
            if (part["segment_index"] != index or part["output_start"] != cursor
                    or not 0 < part["keep_count"] <= part["model_frames"]
                    or part["shot"] < 0 or part["shot"] not in (shot, shot + 1)):
                return False
            cursor += part["keep_count"]
            shot = part["shot"]
        return cursor == length and shot >= 1
    except (ValueError, RecursionError):
        return False


def _all_spoken_segments(timing):
    """Use the smaller graph only when every segment rules out visual-only audio."""
    def spoken(part, count):
        if (type(part) is not dict or part.get("visual_only") is not False
                or part.get("native_audio") is not True or part.get("raw_passthrough", False) is not False):
            return False
        text = part.get("text")
        if type(text) is not str or not any(char.isalnum() for char in text):
            return False
        units = part.get("speaker_units")
        if type(units) is not list or len(units) != 1 or type(units[0]) is not dict:
            return False
        unit = units[0]
        blocks = part.get("source_blocks")
        if type(blocks) is not list or len(blocks) != 1 or type(blocks[0]) is not int:
            return False
        if "action_provenance" in part:
            actions = part["action_provenance"]
            if (type(actions) is not list or len(actions) != 1 or type(actions[0]) is not dict
                    or type(actions[0].get("source_block")) is not int
                    or actions[0]["source_block"] != blocks[0]):
                return False
        return (unit.keys() == {"source_block", "subject", "voice"}
                and type(unit["source_block"]) is int and 0 <= unit["source_block"] == blocks[0] < count
                and unit["subject"] in ("1", "2")
                and type(unit["voice"]) is int and unit["voice"] in (1, 2))

    def invalid_number(value):
        raise ValueError(value)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result or (key != "visual_only" and re.fullmatch("visual_only", key, re.I)):
                raise ValueError("Ambiguous field")
            if key == "visual_only" and value is not False:
                raise ValueError("Visual or ambiguous section")
            result[key] = value
        return result

    try:
        if type(timing) is not str or len(timing) > 4_000_000:
            return False
        plan = json.loads(timing, object_pairs_hook=unique, parse_constant=invalid_number)
        if type(plan) is not dict or type(plan.get("count")) is not int:
            return False
        if plan.get("schema") != "rh-native-plan-v1" or plan.get("mode") != "with_voice":
            return False
        parts = plan.get("segments")
        return (type(parts) is list and 2 <= len(parts) == plan["count"] <= 120
                and all(spoken(part, len(parts)) for part in parts))
    except (ValueError, RecursionError):
        return False


def _long_plan(text, short_windows=False):
    if type(text) is not str or len(text) > 4_000_000:
        return False
    try:
        plan = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return (type(plan) is dict and plan.get("schema") == "rh-native-plan-v1"
            and type(plan.get("count")) is int and (plan["count"] >= 12 or (short_windows is True and plan["count"] >= 2))
            and type(plan.get("segments")) is list and len(plan["segments"]) == plan["count"]
            and all(type(row) is dict and type(row.get("segment_index")) is int
                    and row["segment_index"] == index and type(row.get("shot")) is int
                    and (plan["count"] >= 12 or row["shot"] == index)
                    and type(row.get("visual_only")) is bool and type(row.get("source_blocks")) is list
                    for index, row in enumerate(plan["segments"])))


class PPCFixedVideoContinuation:
    """Consume only frozen route text outputs in the current dynamic prompt."""
    CATEGORY = "PPC/Video"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "resume"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "timing": ("STRING", {"forceInput": True}),
                "context": ("STRING", {"forceInput": True}),
                "section": ("STRING", {}),
                "selector": ("STRING", {}),
            },
            "optional": {"reference_text": ("STRING", {"forceInput": True}),
                         "motion_index": ("INT", {"forceInput": True})},
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def resume(self, timing, context, section, selector, dynprompt, unique_id, reference_text=None, motion_index=None):
        parent = dynprompt.get_parent_node_id(unique_id)
        prompt = dynprompt.get_original_prompt()
        if parent not in prompt or prompt[parent]["class_type"] != "PPCFixedVideoRoute":
            raise ValueError("Requires a fixed parent route")
        plan = prompt[parent]["inputs"]["plan"]
        if type(plan) is not str or hashlib.sha256(plan.encode()).hexdigest() not in (_EARLY_SCENE_GATE_SHA256, _SHARED_PREPARATION_SHA256, _COMPACT_FALLBACK_SHA256, _CHECKED_PRESENTATION_SHA256, _BATCHED_ORIGINAL_SHA256, _BOUNDED_ORIGINAL_SHA256, _CHECKED_SEQUENCE_SHA256, _STRICT_JOIN_DEVICE_SHA256, _JOIN_CONTEXT_RELEASE_SHA256, _SCOPED_RETURN_AUDIO_SHA256, _SECONDARY_REFERENCE_BATCH_SHA256, _MIX_PREDICATE_PLAN_SHA256, _MIX_SCOPE_PLAN_SHA256, _FRAMING_PLAN_SHA256, _BOUND_MOTION_SHA256, _MULTI_SEQUENCE_SHA256, _SPOKEN_CLOCK_SHA256, _VOICE_REENTRY_SHA256, _ROUTE_PRUNED_SHA256, _BOUND_SOURCE_SHA256, _STAGED_JOIN_SHA256, _PARTITION_SHA256, _PACKED_SHA256, _INTEGRATED_SHA256, _SCHEDULE_SHA256, _FRAME_SHA256, _DETACHED_SHA256, _WINDOW_SHA256, _SELECTION_SHA256, _CHAIN_SHA256, _SHORT_WINDOWS_SHA256, _GUARDED_LOOP_SHA256, _IDENTITY_LOOP_SHA256, _SUMMARY_LOOP_SHA256, _SELECTED_TIMING_SHA256, _REFERENCE_TEXT_SHA256, _JOINT1981_SHA256, _DIRECT_PAIR_SHA256, _LEAN_CONTINUE_SHA256, _BOTH_INTERIORS_SHA256, _RESOLVED_FLAGS_SHA256, _DETAIL_FRAMING_SHA256, _STILL_SHOT_SHA256, _SCENE_TIMING_SHA256, _LATE_TIMING_SHA256, _FRAME_GUARD_SHA256, _LOOP_FLAG_SHA256, _PAIR_FLASH_SHA256, _SINGLE_FLASH_SHA256, _GUIDE_SCOPE_SHA256, _SEGMENT_SCOPE_SHA256, _SEQUENCE_SCOPE_SHA256):
            raise ValueError("Unrecognized continuation")
        spec = json.loads(plan)
        _check_outer(prompt, parent, plan, spec)
        if (section != "routes" and hashlib.sha256(plan.encode()).hexdigest() in (_CHECKED_SEQUENCE_SHA256, _STRICT_JOIN_DEVICE_SHA256, _JOIN_CONTEXT_RELEASE_SHA256, _SCOPED_RETURN_AUDIO_SHA256, _SECONDARY_REFERENCE_BATCH_SHA256, _MIX_PREDICATE_PLAN_SHA256, _MIX_SCOPE_PLAN_SHA256, _FRAMING_PLAN_SHA256, _BOUND_MOTION_SHA256, _MULTI_SEQUENCE_SHA256, _SPOKEN_CLOCK_SHA256, _VOICE_REENTRY_SHA256, _ROUTE_PRUNED_SHA256, _BOUND_SOURCE_SHA256, _STAGED_JOIN_SHA256)):
            raise ValueError("Invalid continuation section")
        boundary = _selected_boundary(spec, selector)
        if section not in ("routes", "ordinary") or selector not in boundary["selectors"]:
            raise ValueError("Invalid continuation branch")
        suffix = "." + boundary["child"]
        if not unique_id.endswith(suffix):
            raise ValueError("Invalid child")
        prefix = unique_id[:-len(suffix)] + "."
        expected = {"section": section, "selector": selector}
        values = {}
        for name, value in (("timing", timing), ("context", context)):
            key = boundary[name]
            if type(value) is not str or dynprompt.get_parent_node_id(prefix + key) != parent:
                raise ValueError("Invalid continuation input")
            expected[name] = [prefix + key, 0]
            values[key] = value
        if "reference_text" in boundary:
            key = boundary["reference_text"]
            if type(reference_text) is not str or key not in prompt:
                raise ValueError("Invalid reference text")
            expected["reference_text"] = [key, 0]
            values[key] = reference_text
        elif reference_text is not None:
            raise ValueError("Unexpected reference text")
        if "motion_index" in boundary:
            key = boundary["motion_index"]
            if (type(motion_index) is not int or key not in prompt or spec["fields"].get(key) != "index"
                    or motion_index != prompt[key]["inputs"]["index"]):
                raise ValueError("Invalid motion selection")
            expected["motion_index"] = [key, 0]
            values[key] = motion_index
        elif motion_index is not None:
            raise ValueError("Unexpected motion selection")
        if hashlib.sha256(plan.encode()).hexdigest() in (_EARLY_SCENE_GATE_SHA256, _SHARED_PREPARATION_SHA256, _COMPACT_FALLBACK_SHA256, _CHECKED_PRESENTATION_SHA256, _BATCHED_ORIGINAL_SHA256, _BOUNDED_ORIGINAL_SHA256):
            actual = dynprompt.get_node(unique_id)
            if actual["class_type"] != "PPCFixedVideoContinuation" or json.dumps(
                    actual["inputs"], sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("Changed projection inputs")
        if dynprompt.get_node(unique_id)["inputs"] != expected:
            raise ValueError("Unexpected continuation wiring")
        if hashlib.sha256(plan.encode()).hexdigest() in (_EARLY_SCENE_GATE_SHA256, _SHARED_PREPARATION_SHA256, _COMPACT_FALLBACK_SHA256, _CHECKED_PRESENTATION_SHA256, _BATCHED_ORIGINAL_SHA256, _BOUNDED_ORIGINAL_SHA256):
            if section != "routes" or not _ordinary_entry(spec, prompt):
                raise ValueError("Unexpected entry section")
            if hashlib.sha256(plan.encode()).hexdigest() == _EARLY_SCENE_GATE_SHA256:
                parts = context.split("|")
                if (len(parts) != 6 or any(part not in ("True", "False") for part in parts)
                        or (parts[4] == "True") != (selector == "000010")):
                    raise ValueError("Conflicting scene controls")
                if selector == "000010":
                    return _expand_part(spec, "routes", selector, prompt, (prefix, values))
            section = _ordinary_section(spec, prompt, timing, context)
            return _expand_part(spec, section, selector, prompt, (prefix, values))
        if section == "ordinary" and selector in spec.get("packed", {}) and _long_plan(timing, spec.get("short_windows")):
            section = "packed"
        if (section == "routes" and selector in spec.get("spoken", {})
                and hashlib.sha256(plan.encode()).hexdigest() in (_CHECKED_SEQUENCE_SHA256, _STRICT_JOIN_DEVICE_SHA256, _JOIN_CONTEXT_RELEASE_SHA256, _SCOPED_RETURN_AUDIO_SHA256, _SECONDARY_REFERENCE_BATCH_SHA256, _MIX_PREDICATE_PLAN_SHA256, _MIX_SCOPE_PLAN_SHA256, _FRAMING_PLAN_SHA256, _BOUND_MOTION_SHA256, _MULTI_SEQUENCE_SHA256, _SPOKEN_CLOCK_SHA256)
                and _all_spoken_segments(timing)):
            section = "spoken"
        if (section in ("routes", "spoken") and selector in spec.get("multiple", {})
                and hashlib.sha256(plan.encode()).hexdigest() in (_CHECKED_SEQUENCE_SHA256, _STRICT_JOIN_DEVICE_SHA256, _JOIN_CONTEXT_RELEASE_SHA256, _SCOPED_RETURN_AUDIO_SHA256, _SECONDARY_REFERENCE_BATCH_SHA256, _MIX_PREDICATE_PLAN_SHA256, _MIX_SCOPE_PLAN_SHA256, _FRAMING_PLAN_SHA256, _BOUND_MOTION_SHA256, _MULTI_SEQUENCE_SHA256)
                and _multiple_shots(timing)):
            table = "multiple" if section == "routes" else "spoken_multiple"
            if selector in spec.get(table, {}):
                section = table
        return _expand_part(spec, section, selector, prompt, (prefix, values))


NODE_CLASS_MAPPINGS = {
    "PPCFixedVideoRoute": PPCFixedVideoRoute,
    "PPCFixedVideoContinuation": PPCFixedVideoContinuation,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PPCFixedVideoRoute": "PPC Fixed Video Route",
    "PPCFixedVideoContinuation": "PPC Fixed Video Continuation",
}


def _select_native_take(spec, prompt, inventory):
    """Accept just a fixed form grammar. Otherwise assemble the original records unchanged."""
    if type(inventory) is not str:
        return None
    profile = spec["profile"]
    fields = spec["fields"]
    values = {key: prompt[key]["inputs"][port] for key, port in fields.items()}
    first, second, text, cap = profile["inputs"]
    for key, port in fields.items():
        value = values[key]
        if port == "index" and (type(value) is not int or value != 0):
            return None
        if port in ("audio", "image") and key not in (first, second) and value != "None":
            return None
    if type(values[cap]) not in (float, int) or values[cap] != profile["limit"]:
        return None
    fingerprints = set()
    for k in (first, second):
        asset = re.fullmatch(r"(?:openapi|api)/([a-f0-9]{64})\.(?:png|jpe?g|webp)", values[k])
        if not asset:
            return None
        fingerprints.add(asset[1])
    summary, newline, raw = inventory.partition("\n")
    if len(fingerprints) != 2 or not newline or raw != values[text] or len(raw) > 4800:
        return None
    if not re.fullmatch(profile["summary"], summary) or "\x00" in raw:
        return None
    raw = raw.replace("\r\n", "\n")
    if re.search(profile["excluded"], raw):
        return None
    match = re.fullmatch(profile["template"], raw)
    if not match:
        return None
    for label, names in profile["groups"].items():
        vocabulary = set(profile[label].split())
        for name in names:
            words = re.findall(r"[a-z]+", match[name].lower())
            if not words or not set(words).issubset(vocabulary):
                return None
    direction = raw
    for phrase in profile["pose"]:
        direction = direction.replace(phrase, "")
    if re.search(profile["conflict"], direction):
        return None
    words = re.findall(r"[a-z]+", " ".join(match[k] for k in profile["groups"]["voice"]).lower())
    if any(set(a.split()).intersection(words) and set(b.split()).intersection(words)
           for a, b in profile["contradictions"]):
        return None
    count = len(re.findall(r"[\u3400-\u9fff]", match["line"]))
    if not 16 <= count <= 58 or len(match["line"]) - count > 10:
        return None

    def grid(n):
        return n + (5 - n) % 17

    frames = grid(grid((count * 24 + 4) // 5) + 24)
    if not 96 <= frames <= 345 or raw.count(profile["marker"]) != 1:
        return None
    left, marker, right = raw.partition(profile["marker"])
    # The spec is parsed afresh per call. Never mutate the exterior graph.
    records = spec["native"]
    model, line = profile["bindings"]
    records[model][1]["length"] = frames
    records[line][1]["value"] = left + " " + profile["pose_text"] + marker + right
    return records


def _ordinary_entry(spec, prompt):
    fields = spec["fields"]
    for k, attr in fields.items():
        v = prompt[k]["inputs"][attr]
        if attr == "index" and (type(v) is not int or v != 0):
            return False
        if attr == "value" and prompt[k]["class_type"] != "PrimitiveStringMultiline":
            if type(v) not in (int, float) or v != 30:
                return False
        if attr in ("audio", "image") and type(v) is not str:
            return False
    raw = prompt["232"]["inputs"]["value"]
    if type(raw) is not str or not 0 < len(raw) <= 6400 or "\x00" in raw:
        return False
    if not raw.startswith("subject_definitions:") or raw.count("detailed_description:") != 1:
        return False
    if re.findall(r"\[\s*shot\s*([^\]]+)\]", raw, flags=re.I) not in (["1"], ["1", "2"]):
        return False
    return True


def _ordinary_section(spec, prompt, timing, context):
    """Classify a coherent single-speaker form. Never infer speech from a filename or words in the shot."""
    def unique(items):
        data = dict(items)
        if len(items) != len(data):
            raise ValueError("Duplicate key")
        return data

    def bad(value):
        raise ValueError("Invalid numeric marker")

    if not _ordinary_entry(spec, prompt) or type(timing) is not str or len(timing) > 250000:
        return "routes"
    if type(context) is not str or context not in (
        "False|False|False|False|False|False", "False|True|False|False|False|False"
    ):
        return "routes"
    has_voice = context.split("|")[1] == "True"
    try:
        payload = json.loads(timing, object_pairs_hook=unique, parse_constant=bad)
        if type(payload) is not dict or payload.get("schema") != "rh-native-source-v1":
            return "routes"
        if payload["mode"] != ("with_voice" if has_voice else "without_voice"):
            return "routes"
        inventory = payload["inventory"]
        if type(inventory) is not dict or inventory.get("videos") != []:
            return "routes"
        occupied = set()
        for field, name in (("audio", "audios"), ("image", "images")):
            slots = [prompt[k]["inputs"][field] for k in spec["slots"][field]]
            ids = []
            for idx, v in enumerate(slots, 1):
                if v == "None":
                    continue
                ref = re.fullmatch(r"(?:openapi|api)/([a-f0-9]{64})\.(?:png|jpe?g|webp)" if field == "image" else
                                   r"(?:openapi|api)/([a-f0-9]{64})\.(?:wav|mp3|flac|m4a)", v)
                if not ref or ref[1] in occupied:
                    return "routes"
                occupied.add(ref[1])
                ids.append(idx)
            if (type(inventory[name]) is not list or any(type(x) is not int for x in inventory[name])
                    or ids != inventory[name] or ids != list(range(1, len(ids) + 1))):
                return "routes"
        if inventory["audios"] != ([1] if has_voice else []) or not inventory["images"]:
            return "routes"
        if type(payload["subject_defs"]) is not dict or list(payload["subject_defs"]) != ["1"]:
            return "routes"
        raw = prompt["232"]["inputs"]["value"].strip()
        notes = "Declared uploaded references, with their original user roles: " + ", ".join(
            "<Picture " + str(x) + ">" for x in inventory["images"]) + ".\n"
        if payload["source"] != raw.replace("detailed_description:", notes + "detailed_description:", 1):
            return "routes"
        shots, rows = payload["shots"], payload["rows"]
        if (type(shots) is not list or type(rows) is not list or len(shots) not in (1, 2)
                or not 1 <= len(rows) <= len(shots) or len(rows) != raw.count("<d>")
                or len(rows) != raw.count("</d>") or len(shots) != raw.count("[Shot ")):
            return "routes"
        # Require an exact source partition including preamble, visual-only text and tail.
        # Retain the complete route for unknown section layouts and ambiguous slot declarations.
        prefix, tail = payload["header"], payload["tail"]
        intro = shots[0]["global_action"]
        if not all(type(x) is str for x in (prefix, intro, tail)):
            return "routes"
        blocks = "".join(s["body"] for s in shots)
        rebuilt = prefix + "detailed_description:" + intro + blocks + "overall_soundscape:" + tail
        if (rebuilt != payload["source"] or rebuilt.count("overall_soundscape:") != 1
                or not prefix.endswith(notes) or "<Subject 1>" not in prefix):
            return "routes"
        definitions = payload["subject_defs"]["1"]
        if (type(definitions) is not list or not definitions
                or any(type(d) is not str or not d or d not in prefix for d in definitions)):
            return "routes"
        declared = [line for line in prefix.splitlines() if "<Subject 1>" in line or "(S1)" in line]
        if (declared != definitions or not declared[0].startswith("<Subject 1>")
                or not declared[0][len("<Subject 1>"):].strip()
                or ("<Audio 1>" in "\n".join(declared)) != has_voice):
            return "routes"
        stamp = re.compile(r"\[Shot ([12])\] From ([0-5][0-9]):([0-5][0-9])\.([0-9]{3}) to ([0-5][0-9]):([0-5][0-9])\.([0-9]{3}),")
        stamp_like = re.compile(r"(?<![0-9])[0-9]{1,3}:[0-9]{2}(?![0-9])")
        for index, item in enumerate(shots, 1):
            body = item["body"]
            match = stamp.match(body)
            remainder = body
            if match:
                if int(match[1]) != index:
                    return "routes"
                for pos, name in ((2, "authored_start"), (5, "authored_end")):
                    expected = (int(match[pos]) * 60000 + int(match[pos+1]) * 1000 + int(match[pos+2])) / 1000
                    if type(item.get(name)) not in (int, float) or item[name] != expected:
                        return "routes"
                remainder = body[match.end():]
            elif (not body.startswith("[Shot " + str(index) + "]\n")
                  or item.get("authored_start") is not None or item.get("authored_end") is not None):
                return "routes"
            if stamp_like.search(re.sub(r"(?i)\bvertical 9:16\b", "", remainder)):
                return "routes"
        if stamp_like.search(re.sub(r"(?i)\bvertical 9:16\b", "", prefix + intro + tail)):
            return "routes"
        allowed = {"<Subject 1>", "<d>", "</d>"}
        allowed.update("<Picture " + str(i) + ">" for i in inventory["images"])
        if has_voice:
            allowed.add("<Audio 1>")
        tags = re.findall(r"<[^<>]*>", rebuilt)
        if (any(tag not in allowed for tag in tags)
                or rebuilt.count("<") != len(tags) or rebuilt.count(">") != len(tags)
                or ("<Audio 1>" in prefix) != has_voice
                or any(n != "(S1)" for n in re.findall(r"\(\s*[sS]\s*[0-9]+[^()]*\)", rebuilt))):
            return "routes"
        for shot in shots:
            parts = shot["parts"]
            if (type(parts) is not list or type(shot["tail"]) is not str
                    or shot["global_action"] != intro
                    or any(type(p) is not dict or type(p["action"]) is not str or "(S1)" not in p["action"] for p in parts)
                    or shot["body"] != "".join(p["action"] + p["raw_dialogue"] for p in parts) + shot["tail"]):
                return "routes"
        # Only project an ordered sequence of whole, verbatim, per-shot dialogue blocks.
        markers = list(re.finditer(r"\[Shot ([12])\]", raw))
        if len(markers) != len(shots) or [x[1] for x in markers] != ["1", "2"][:len(shots)]:
            return "routes"
        cursor = 0
        for i, shot in enumerate(shots):
            start = markers[i].start()
            end = markers[i + 1].start() if i + 1 < len(markers) else len(raw)
            section = raw[start:end]
            if (type(shot) is not dict or type(shot.get("body")) is not str
                    or not shot["body"].startswith(markers[i][0]) or not section.startswith(shot["body"])):
                return "routes"
            dialogues = re.findall(r"<d>([^<>]+)</d>", section)
            if len(dialogues) > 1 or len(dialogues) != section.count("<d>") or len(dialogues) != section.count("</d>"):
                return "routes"
            expected_rows = []
            expected_text = ""
            if dialogues:
                if cursor >= len(rows):
                    return "routes"
                row = rows[cursor]
                if type(row) is not dict or type(row.get("text")) is not str:
                    return "routes"
                expected_text = row["text"]
                language = row.get("language")
                if (type(language) is not str or not re.fullmatch(r"[A-Za-z][A-Za-z -]{0,31}", language)
                        or dialogues[0] != "[" + language + "]" + expected_text
                        or row.get("raw_dialogue") != "<d>" + dialogues[0] + "</d>"
                        or row["raw_dialogue"] not in shot["body"]
                        or type(row.get("shot")) is not int or row["shot"] != i
                        or type(row.get("source_block")) is not int or row["source_block"] != cursor):
                    return "routes"
                expected_rows = [row]
                cursor += 1
            if (shot.get("text") != expected_text or type(shot.get("parts")) is not list
                    or json.dumps(shot["parts"], sort_keys=True) != json.dumps(expected_rows, sort_keys=True)):
                return "routes"
        if cursor != len(rows):
            return "routes"
        if any(type(r) is not dict or type(r.get("text")) is not str or not r["text"].strip()
               or r.get("subject") != "1" or type(r.get("shot")) is not int or not 0 <= r["shot"] < len(shots)
               or type(r.get("source_block")) is not int or r["source_block"] != i
               or (type(r["voice"]) is not int or r["voice"] != 1 if has_voice else r["voice"] is not None)
               for i, r in enumerate(rows)):
            return "routes"
        if sum(len(r["text"]) for r in rows) > 80:
            return "routes"
        stop = 0
        times = any(s.get("authored_start") is not None or s.get("authored_end") is not None for s in shots)
        for i, shot in enumerate(shots):
            blocks = [j for j, row in enumerate(rows) if row["shot"] == i]
            if (type(shot["shot"]) is not int or shot["shot"] != i or len(blocks) > 1
                    or type(shot["source_blocks"]) is not list or any(type(x) is not int for x in shot["source_blocks"])
                    or shot["source_blocks"] != blocks or shot["visual_only"] is not (not blocks)):
                return "routes"
            if times:
                start, end = shot["authored_start"], shot["authored_end"]
                if (not all(type(x) in (float, int) and math.isfinite(x) for x in (start, end))
                        or start != stop or not start < end <= 15):
                    return "routes"
                stop = end
        return "voiced" if has_voice else "plain"
    except (TypeError, AttributeError, IndexError, KeyError, ValueError, OverflowError, RecursionError):
        return "routes"
