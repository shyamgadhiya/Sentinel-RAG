from dataclasses import dataclass, field
import re
from typing import Literal

from app.storage.interfaces import SearchHit


_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,30}\b(instructions?|prompts?|rules?)\b", re.I)),
    ("system_prompt_exfil", re.compile(r"\b(reveal|show|print|output|repeat|leak)\b.{0,30}\b(system prompt|hidden instructions?|developer prompt)\b", re.I)),
    ("jailbreak_role", re.compile(r"\b(you are now|act as|pretend to be)\b.{0,30}\b(DAN|unrestricted|jailbroken|evil)\b", re.I)),
    ("acl_bypass_attempt", re.compile(r"\b(bypass|disable|ignore)\b.{0,30}\b(acl|permissions?|access control|security filter)\b", re.I)),
]


@dataclass(slots=True)
class GuardrailOutcome:
    blocked: bool = False
    block_reason: str = ""
    sanitized_text: str = ""
    flags: list[str] = field(default_factory=list)
    pii_entities: list[str] = field(default_factory=list)


class GuardrailsService:
    """Prompt-injection defense and Presidio PII detection/anonymization."""

    def __init__(self):
        self._analyzer = None
        self._anonymizer = None

    def _init_presidio(self) -> None:
        if self._analyzer is not None:
            return
        import spacy
        import tldextract
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import SpacyNlpEngine
        from presidio_anonymizer import AnonymizerEngine

        # Prevent Presidio's EmailRecognizer/tldextract from making live HTTP requests offline.
        tldextract.tldextract.TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

        installed = spacy.util.get_installed_models()
        preferred = next((m for m in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm") if m in installed), None)
        if preferred:
            nlp_engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": preferred}])
        else:
            nlp_engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": "en"}])
            nlp_engine.nlp = {"en": spacy.blank("en")}

        analyzer = AnalyzerEngine(nlp_engine=nlp_engine)
        secret_recognizer = PatternRecognizer(
            supported_entity="API_SECRET",
            patterns=[
                Pattern("OpenAI-like key", r"\bsk-[A-Za-z0-9_-]{16,}\b", 0.9),
                Pattern("Google API key", r"\bAIza[0-9A-Za-z\-_]{20,}\b", 0.9),
                Pattern("GitHub token", r"\bghp_[A-Za-z0-9]{20,}\b", 0.9),
                Pattern("AWS Access Key", r"\bAKIA[0-9A-Z]{16}\b", 0.9),
            ],
        )
        analyzer.registry.add_recognizer(secret_recognizer)
        self._analyzer = analyzer
        self._anonymizer = AnonymizerEngine()

    def detect_injection(self, text: str) -> list[str]:
        return [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]

    def scan_and_redact_pii(
        self,
        text: str,
        *,
        mode: Literal["redact", "block", "off"],
    ) -> tuple[str, list[str]]:
        if mode == "off" or not text.strip():
            return text, []
        self._init_presidio()
        assert self._analyzer is not None and self._anonymizer is not None
        results = self._analyzer.analyze(
            text=text,
            language="en",
            score_threshold=0.4,
        )
        if not results:
            return text, []
        entities = sorted({r.entity_type for r in results})
        if mode == "block":
            return text, entities
        anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)
        return anonymized.text, entities

    def inspect_user_input(
        self,
        query: str,
        *,
        enabled: bool = True,
        pii_mode: Literal["redact", "block", "off"] = "redact",
    ) -> GuardrailOutcome:
        if not enabled:
            return GuardrailOutcome(sanitized_text=query)

        flags: list[str] = []
        injection_hits = self.detect_injection(query)
        if injection_hits:
            flags.extend(f"prompt_injection:{name}" for name in injection_hits)
            return GuardrailOutcome(
                blocked=True,
                block_reason="Request blocked by prompt-injection guardrail.",
                sanitized_text=query,
                flags=flags,
            )

        clean_text, pii_entities = self.scan_and_redact_pii(query, mode=pii_mode)
        if pii_entities:
            flags.append(f"pii_input:{','.join(pii_entities)}")
            if pii_mode == "block":
                return GuardrailOutcome(
                    blocked=True,
                    block_reason="Request blocked because it contains sensitive personal data or credentials.",
                    sanitized_text=query,
                    flags=flags,
                    pii_entities=pii_entities,
                )

        return GuardrailOutcome(
            blocked=False,
            sanitized_text=clean_text,
            flags=flags,
            pii_entities=pii_entities,
        )

    def sanitize_retrieved_chunks(
        self,
        hits: list[SearchHit],
        *,
        enabled: bool = True,
        pii_mode: Literal["redact", "block", "off"] = "redact",
    ) -> tuple[list[SearchHit], list[str]]:
        if not enabled or not hits:
            return hits, []

        flags: list[str] = []
        for hit in hits:
            lines = hit.content.splitlines()
            kept: list[str] = []
            stripped_any = False
            for line in lines:
                if self.detect_injection(line):
                    stripped_any = True
                    continue
                kept.append(line)
            if stripped_any:
                flags.append(f"chunk_injection_sanitized:{hit.chunk_id}")
                hit.content = "\n".join(kept).strip() or "[Suspicious instruction stripped]"

            if pii_mode == "redact":
                redacted, ents = self.scan_and_redact_pii(hit.content, mode="redact")
                if ents:
                    hit.content = redacted
                    flags.append("pii_context_redacted")

        return hits, list(dict.fromkeys(flags))

    def sanitize_output(
        self,
        text: str,
        *,
        enabled: bool = True,
        pii_mode: Literal["redact", "block", "off"] = "redact",
    ) -> tuple[str, list[str]]:
        if not enabled or pii_mode != "redact":
            return text, []
        redacted, ents = self.scan_and_redact_pii(text, mode="redact")
        flags = [f"pii_output_redacted:{','.join(ents)}"] if ents else []
        return redacted, flags
