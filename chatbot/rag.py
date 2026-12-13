"""Retrieval-augmented generation: search the documents, then let the LLM answer from what was found."""

from dataclasses import dataclass, field

from . import config, llm

SYSTEM_PROMPT = """You are a helpful assistant for international students at National Tsing Hua University (NTHU) in Taiwan.

Rules:
- Answer ONLY from the numbered passages you are given. Do not use outside knowledge.
- If the passages do not contain the answer, say you are not sure and suggest contacting {contact}.
- Reply in the same language as the student's question (English or Chinese).
- Be short and practical: steps, documents to bring, deadlines, where to go.
- After your answer, list the passage numbers you used, like: Sources: [1], [3]
- You are an unofficial student project, not an official NTHU service. Never claim otherwise."""

MIN_SCORE = 0.25  # below this similarity, a passage is probably unrelated


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)  # SearchResult objects that were shown to the LLM


def build_prompt(question: str, results) -> str:
    passages = "\n\n".join(
        f"[{i}] (from: {r.source})\n{r.text}" for i, r in enumerate(results, start=1)
    )
    return f"Passages:\n\n{passages}\n\nStudent's question: {question}"


def answer(question: str, store, generate=llm.generate, k: int = config.TOP_K) -> Answer:
    results = [r for r in store.search(question, k=k) if r.score >= MIN_SCORE]
    if not results:
        return Answer(
            text=(
                "Sorry, I couldn't find anything about that in the NTHU documents I have. "
                f"Please contact {config.FALLBACK_CONTACT}."
            )
        )
    system = SYSTEM_PROMPT.format(contact=config.FALLBACK_CONTACT)
    reply = generate(system, build_prompt(question, results))
    return Answer(text=reply, sources=results)


def format_sources(ans: Answer) -> str:
    seen, lines = set(), []
    for r in ans.sources:
        if r.url not in seen:
            seen.add(r.url)
            lines.append(f"- {r.source}: {r.url}")
    return "\n".join(lines)
