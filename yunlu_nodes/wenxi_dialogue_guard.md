# ComfyUI Wenxi Dialogue Guard

Two fixed-function nodes for keeping authored dialogue separate from creative visual expansion in MiniMax H3 workflows. Python 3.10+, standard library only.

| Node | Contract |
| --- | --- |
| `WenxiPrepareLockedDialogue` | Reads the original script and effective mode, duration, creative switch and optional audio-slot presence. Outputs an expansion request limited to visible action, a locked dialogue plan and a routing flag. |
| `WenxiApplyLockedDialogue` | Checks visual beats against the locked plan, then renders exact dialogue, speakers, per-turn windows and a speech-free ending. Returns the workflow's existing prompt when the visual reply fails validation. |

Install this repository as a directory under `ComfyUI/custom_nodes` and restart the ComfyUI runtime. Wire the expansion request to a Qwen text branch that returns JSON. Route the protected output on the routing flag and retain the existing branch as the fallback. The upload-slot booleans are required on eligible multi-reference routes.

The current compiler handles quoted, attributed lines in a continuous take. It preserves original routing for authored cuts, explicit image tags, unsupported voice mappings and short keyframe inputs. An example of source format is `店员问：“用蓝线吗？”`. An off-screen turn can be marked before the speech verb, for example `师傅（画外）说：“可以。”`. When using reference audio, declare each occupied slot with a line such as `师傅音色：<Audio 1>`.

Tested locally with actual Qwen responses. RunningHub deployment, native sound and final video quality require validation in the target runtime.
