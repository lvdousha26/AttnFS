# AttnFS

**Reducing Recomputation in Streaming Code Reading**

A decoder can reuse cached key–value states up to the first token that changes. Shortening two different source pages by the same amount can therefore lead to very different amounts of work. AttnFS chooses which old pages to shorten, checks whether another edit inside the affected suffix would save work, and fits source lines back into the available space.

This repository contains the core implementation, an offline example and regression tests for the manuscript *AttnFS: Reducing Recomputation in Streaming Code Reading*.

## Try the paper example

Use Python 3.10 or newer. Run the commands from the repository root in a fresh virtual environment.

```bash
git clone https://github.com/lvdousha26/AttnFS.git
cd AttnFS
python -m pip install -r requirements.txt
python -m examples.read6
python -m scripts.run_tests
```

The example and tests run on CPU without downloading model weights. Both use `RunLogger` and save records under `outputs/runs/<id>/`. Keep those directories private. Run metadata includes the host, working directory and command arguments.

### Read six, step by step

[The input](examples/read6.json) contains numerical page spans, stub lengths, prior credits and token counts from the sixth read of the pressure-order example in Figures 2 and 3. Page IDs are zero-based.

| Decision | Expected replay |
| --- | --- |
| Free at least 2,793 tokens | P5 alone frees 2,618. P4 frees 3,265, so the initial batch contains P4 (`tool_3`). |
| Test a tail edit | The selector proposes P5 (`tool_4`). The estimated suffix with bare stubs shrinks from 2,694 to 76 tokens. |
| Allocate excerpts | The allowance is 469 tokens. Subtracting 76 leaves 393, split into quotas of 261 for P4 and 132 for P5. |

The replay ends at the proposal and allocation stage. It does not reconstruct the source text, accept the trial, execute the model or measure latency. The regression suite also checks acceptance and rollback with synthetic source pages.

## Implementation guide

| Paper component | Entry point |
| --- | --- |
| Page boundaries and token IDs | [Page table](attnfs/core/page_table.py) and [context manager](attnfs/core/gdsf_gc.py) |
| Shared rebuild cost and exact batch selection | [initial_batch](attnfs/stream.py) calls [choose](attnfs/core/joint_gc.py) with `variant="no_value"`. The generic default uses a different objective. |
| Trial and rollback | [extension and compress](attnfs/core/p3_tail.py) |
| Excerpt limits, line ranking and re-encoding | [allocate, excerpt and protect](attnfs/core/p2_guard.py) |
| Reservation and loss checks | [Bank](attnfs/core/p4_bank.py) and [LossBank](attnfs/core/p5_loss.py) |
| Attention credit | [AttentionProbe](attnfs/core/attention_probe.py) and [capture checks](attnfs/engine/capture.py) |
| Incremental inference | [HFHookBackend](attnfs/engine/hf_hook_backend.py) |

The exact selector supports up to 27 eligible pages. It uses previous-prompt spans, excluding the incoming page. The manager encodes chunks separately and assigns the separator to the following chunk. Pass the resulting token IDs to the backend to preserve alignment.

For the localization policy, apply `LossBank("safe")` after the initial selection, reusing one bank per stream. The controlled tail comparison uses `protect` for the baseline and `compress` with the `tail` policy for the intervention. The final answer starts with an empty cache.

## Scope

The optional Hugging Face backend requires a compatible PyTorch, Transformers and Accelerate installation. The default tests exercise alignment without loading a model. This release excludes experiment orchestration, benchmark source code, patch labels, model weights, private run logs and infrastructure settings. Reproducing the full hardware experiments requires additional inputs and setup.

## License

The code is distributed under the [MIT License](LICENSE).
