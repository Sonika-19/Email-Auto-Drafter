import argparse
from textwrap import dedent
from typing import Iterable
from transformers import pipeline


def build_prompt(points: list[str], tone: str) -> str:
    cleaned_points = [point.strip() for point in points if point.strip()]
    if not cleaned_points:
        raise ValueError("At least one bullet point is required.")
    bullets = "; ".join(cleaned_points)
    example = dedent(
        """
        Example:
        Key points to cover: Sick leave; Doctor appointment; Back Thursday.
        Email:
        Dear team,
        I hope you are doing well. I'm writing to let you know I'll be out on sick leave Monday for a doctor appointment but expect to be back in the office by Thursday morning. Please let me know if anything urgent comes up while I'm away.
        Thanks for your understanding,
        Alex
        """
    ).strip()

    prompt = dedent(
        f"""
        You are a courteous professional email assistant.
        Write a concise email (3-5 sentences) that covers every point below.
        Maintain a {tone} tone.
        Include a greeting and a short closing.
        The output must be a single paragraph of prose with no bullet points.
        {example}
        Now craft the email that covers these key points: {bullets}.
        Email:
        Dear team,
        """
    ).strip()
    return prompt


def _collapse_lines(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def _format_points(points: Iterable[str]) -> str:
    items = [p.strip() for p in points if p.strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _fallback_email(points: list[str]) -> str:
    summary = _format_points(points)
    body = (
        "Dear team,\n\n"
        f"I hope you're well. I'm writing to share a quick update: {summary}.\n\n"
        "Thanks for your understanding,\n"
        "Your colleague"
    )
    return body


def _clean_generation(raw: str, points: list[str]) -> str | None:
    stripped = raw.strip()
    if not stripped:
        return None
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not lines:
        return None
    if any(line.startswith("-") for line in lines[:3]):
        return None
    paragraph = _collapse_lines(stripped)
    lower_para = paragraph.lower()
    if lower_para.count("maintain a") > 1 or lower_para.count("thank you") > 3:
        return None
    if len(paragraph.split()) < 12:
        return None
    if not any(point.lower() in lower_para for point in points):
        return None
    return paragraph


def generate_email(points: list[str], tone: str, model: str, max_new_tokens: int,
                   temperature: float, top_p: float, deterministic: bool) -> str:
    prompt = build_prompt(points, tone)
    generator = pipeline("text-generation", model=model)
    outputs = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=not deterministic,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    raw = outputs[0]["generated_text"][len(prompt):]
    cleaned = _clean_generation(raw, points)
    if cleaned:
        return cleaned
    fallback = _fallback_email(points)
    return fallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draft a polite email from bullet points using Hugging Face pipelines.")
    parser.add_argument(
        "points",
        nargs="+",
        help="Bullet points or short phrases that the email must cover.",
    )
    parser.add_argument(
        "--tone",
        default="polite",
        help="Tone to follow (polite, enthusiastic, urgent, etc.).",
    )
    parser.add_argument(
        "--model",
        default="distilgpt2",
        help="Hugging Face text-generation model to load.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=180,
        dest="max_new_tokens",
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.9,
        help="Sampling temperature; higher is more creative.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p nucleus sampling parameter.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable sampling for more deterministic drafts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    email = generate_email(
        points=args.points,
        tone=args.tone,
        model=args.model,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        deterministic=args.deterministic,
    )
    print("\n--- Email Draft ---\n")
    print(email)


if __name__ == "__main__":
    main()
