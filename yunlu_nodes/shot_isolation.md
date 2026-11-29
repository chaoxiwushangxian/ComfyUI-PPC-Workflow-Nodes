# ComfyUI PPC Shot Isolation

Two fixed ComfyUI nodes for H3 workflows that compile a multi-shot script into per-shot prompts and reference inputs.

| Class | Purpose |
| --- | --- |
| `PPCShotVoiceVisualScopeV2` | Reads a segment and its reference inventory. When the speaker is explicitly off camera, it emits the scope metadata consumed by the workflow's downstream reference selectors. |
| `PPCShotLocalPromptV1` | Reads the selector payload, current segment, and source environment. It removes supported cross-shot descriptions and adds a visible sequence for recognized physical transitions. |

## Installation

Clone this repository into `ComfyUI/custom_nodes` and restart the ComfyUI instance that will execute the workflow.

```bash
git clone https://github.com/chaoxiwushangxian/ComfyUI-PPC-Shot-Isolation.git ComfyUI/custom_nodes/ComfyUI-PPC-Shot-Isolation
```

The package uses the Python standard library. Add the nodes by class name. Their sockets accept JSON-encoded strings. Connect them to an existing workflow that supplies compatible shot metadata. The first node relies on downstream selectors to apply its scope metadata to the actual image slots.

For hosted ComfyUI, the node classes must also be registered on the execution worker. The public repository provides the source for installation.
