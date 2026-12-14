# GroundedQA evaluation

Selected method: lexical; threshold 0.05, using development questions only.
Held-out selected-method recall@3: 100.0%.

The corpus and questions are small, authored educational fixtures, not a public leaderboard or independent human annotation study. The split tests new questions against a shared corpus; it does not establish unseen-document transfer. LSA is a conventional low-rank TF-IDF projection, not a pretrained transformer or a claimed semantic-embedding service.

Answers are exact retrieved quotations with source IDs. Quotation provenance is enforced, but relevant-answer coverage and support for arbitrary claims are not guaranteed. No external LLM inference, hallucination-rate certification or claim-support classifier is implemented. Absent-answer results on four held-out cases are too small to establish robust out-of-domain rejection. Prompt-injection text is treated as a query string and cannot invoke tools or execute instructions.
