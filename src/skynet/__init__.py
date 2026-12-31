"""Skynet Positivity: Corrective token-span LLM training for Windows-MCP.

Core invariants:
1. Pure positivity: Every token loss weight is strictly >= 0 (no negative rewards,
   no DPO rejected-branch penalties, no RLHF preference models).
2. Corrective span focus: Wrong model token sequences are replaced with exact minimal
   corrected token sequences; loss concentrates on corrected spans and deletion boundaries.
3. Zero model bloat: Compact LoRA adapters are merged back into the base weights so the
   parameter count remains strictly unchanged.
4. Anti-sycophancy: Data filters and prompts strip human-pleasing filler and enforce
   direct, verifiable Windows-MCP tool usage.
"""

__version__ = "0.1.0"
