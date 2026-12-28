import base64
import io
import json
import math
import os
import pickle
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict
from urllib.parse import urlparse

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from tavily import TavilyClient

try:
    from sklearn.linear_model import PassiveAggressiveClassifier
except ImportError:
    PassiveAggressiveClassifier = None


BASE_DIR = Path(__file__).resolve().parent.parent
NEWS_CSV_PATH = BASE_DIR / "news.csv"
MODEL_PKL_PATH = BASE_DIR / "model.pkl"

VERDICT_TRUE = "TRUE / VERIFIED"
VERDICT_FALSE = "FALSE / FAKE"
VERDICT_MISLEADING = "MISLEADING / UNVERIFIED"

CREDIBLE_DOMAIN_HINTS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "npr.org",
    "pbs.org",
    "nytimes.com",
    "washingtonpost.com",
    "wsj.com",
    "theguardian.com",
    "bloomberg.com",
    "economist.com",
    "nature.com",
    "science.org",
    "who.int",
    "cdc.gov",
    "nasa.gov",
    "nih.gov",
    "gov.uk",
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "fullfact.org",
    "leadstories.com",
    "altnews.in",
    "boomlive.in",
    "thehindu.com",
    "indianexpress.com",
    "aljazeera.com",
    "cnbc.com",
    "forbes.com",
    "time.com",
    "abcnews.go.com",
    "cbsnews.com",
    "nbcnews.com",
    "usatoday.com",
}

FACT_CHECK_DOMAINS = {
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "fullfact.org",
    "leadstories.com",
    "altnews.in",
    "boomlive.in",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "must", "can", "that", "this", "these", "those", "it", "its",
    "he", "she", "they", "we", "you", "who", "whom", "which", "what", "when",
    "where", "why", "how", "not", "no", "nor", "if", "then", "than", "so", "yet",
    "also", "about", "into", "over", "after", "before", "between", "under", "during",
    "while", "due", "amid", "says", "said", "told", "new", "more", "most", "other",
}

SENSATIONAL_TERMS = {
    "shocking", "unprecedented", "miracle", "secret", "banned", "exposed", "hoax",
    "urgent", "breaking", "viral", "guaranteed", "cover-up", "hiding", "catastrophic",
    "overnight", "bombshell", "leaked", "conspiracy", "mainstream media", "wake up",
    "doctors hate", "total darkness", "censored", "mind-blowing", "unbelievable",
    "secretly", "destroy", "apocalypse", "deadly", "forever", "never seen before",
    "100%", "they don't want you to know", "share before deleted", "must watch",
}

ATTRIBUTION_TERMS = {
    "according to", "announced", "reported", "published", "spokesperson",
    "statement", "study", "researchers", "journal", "official", "ministry",
    "department", "agency", "press release", "transcript", "data", "confirmed",
    "survey", "committee", "court", "federal", "university",
}

REFUTATION_PHRASES = {
    "hoax", "fact check", "fact-check", "debunk", "debunked", "false claim",
    "fabricated", "satire", "satirical", "untrue", "not true", "did not",
    "never confirmed", "no evidence", "baseless", "rumor", "scam", "fake news",
    "altered image", "digitally altered", "out of context", "misleading claim",
    "falsehood", "is false", "are false", "not real", "completely false",
}


class VerificationResult(TypedDict):
    verdict: str
    badge_class: str
    confidence: float
    explanation: str
    detection_risk_score: float
    agent_trace: List[Dict[str, Any]]
    verified_sources: List[Dict[str, Any]]
    extracted_claims: List[str]
    extracted_text: str
    error_message: Optional[str]


class PipelineState(TypedDict, total=False):
    input_type: str
    raw_text: str
    image_bytes: Optional[bytes]
    image_mime: str
    llm_api_key: str
    search_api_key: str
    llm_available: bool

    cleaned_text: str
    visual_context: str
    key_claims: List[str]
    entities: List[str]
    dates: List[str]
    locations: List[str]
    input_summary: str

    baseline_label: str
    baseline_risk_score: float
    baseline_margin: float
    sensationalism_score: float
    clickbait_framing: str
    emotional_manipulation: str
    attribution_quality: str
    red_flags: List[str]
    neural_risk_score: float
    detection_risk_score: float
    linguistic_summary: str

    search_queries: List[str]
    raw_sources: List[Dict[str, Any]]
    search_answers: List[str]
    web_evidence_summary: str

    verdict: str
    badge_class: str
    confidence: float
    explanation: str
    verified_sources: List[Dict[str, Any]]
    agent_trace: List[Dict[str, Any]]
    error_message: Optional[str]


class BaselineDetector:
    """Statistical TF-IDF and linear classifier baseline from the repository dataset."""

    def __init__(self) -> None:
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._classifier: Optional[Any] = None
        self._initialized = False

    def _ensure_loaded(self) -> bool:
        if self._initialized:
            return self._vectorizer is not None and self._classifier is not None

        self._initialized = True
        if not NEWS_CSV_PATH.exists():
            return False

        try:
            dataframe = pd.read_csv(NEWS_CSV_PATH)
            x = dataframe["text"].fillna("")
            y = dataframe["label"]
            x_train, _, y_train, _ = train_test_split(
                x, y, test_size=0.2, random_state=0
            )
            vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
            tfidf_x_train = vectorizer.fit_transform(x_train)

            classifier = None
            if MODEL_PKL_PATH.exists():
                try:
                    with open(MODEL_PKL_PATH, "rb") as model_file:
                        loaded = pickle.load(model_file)
                    if hasattr(loaded, "predict") and hasattr(loaded, "decision_function"):
                        _ = loaded.decision_function(tfidf_x_train[:1])
                        classifier = loaded
                except Exception:
                    classifier = None

            if classifier is None:
                if PassiveAggressiveClassifier is not None:
                    classifier = PassiveAggressiveClassifier(max_iter=50, random_state=0)
                else:
                    classifier = SGDClassifier(
                        loss="hinge",
                        penalty=None,
                        learning_rate="pa1",
                        eta0=1.0,
                        max_iter=50,
                        random_state=0,
                    )
                classifier.fit(tfidf_x_train, y_train)

            self._vectorizer = vectorizer
            self._classifier = classifier
            return True
        except Exception as exc:
            print(f"[BaselineDetector] Initialization warning: {exc}")
            return False

    def score(self, text: str) -> Dict[str, Any]:
        clean = (text or "").strip()
        if not clean or not self._ensure_loaded():
            return {
                "label": "UNAVAILABLE",
                "risk_score": 50.0,
                "margin": 0.0,
            }

        vectorized = self._vectorizer.transform([clean])
        pred = str(self._classifier.predict(vectorized)[0])
        raw_margin = float(self._classifier.decision_function(vectorized)[0])
        classes = [str(c).upper() for c in self._classifier.classes_]

        if len(classes) == 2 and classes[1] == "FAKE":
            fake_logit = raw_margin
        else:
            fake_logit = -raw_margin

        bounded_logit = max(min(fake_logit * 1.4, 20.0), -20.0)
        fake_risk = 100.0 / (1.0 + math.exp(-bounded_logit))
        return {
            "label": pred.upper(),
            "risk_score": round(fake_risk, 1),
            "margin": round(raw_margin, 3),
        }


_BASELINE_DETECTOR = BaselineDetector()


def _create_llm(api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
    )


def _extract_response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _try_invoke_llm(api_key: str, messages: List[Any]) -> Optional[Dict[str, Any]]:
    if not api_key:
        return None
    try:
        llm = _create_llm(api_key)
        response = llm.invoke(messages)
        parsed = _parse_json_payload(_extract_response_text(response))
        return parsed if parsed else None
    except Exception:
        return None


def _prepare_image_data_uri(image_bytes: bytes, fallback_mime: str) -> str:
    with Image.open(io.BytesIO(image_bytes)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        max_dim = 1600
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        if img.mode == "RGBA":
            img.save(buf, format="PNG")
            mime = "image/png"
        else:
            img.save(buf, format="JPEG", quality=90)
            mime = "image/jpeg"
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        final_mime = mime or fallback_mime or "image/jpeg"
        return f"data:{final_mime};base64,{encoded}"


def _windows_ocr_extract(image_bytes: bytes) -> Dict[str, Any]:
    """Perform local optical character recognition and visual metadata inspection."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        width, height = img.size
        img_format = img.format or "IMAGE"
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        if max(img.size) < 400:
            scale = 2
            img = img.resize((width * scale, height * scale), Image.Resampling.BICUBIC)
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_path = tmp.name
        img.save(tmp_path, format="PNG")
        tmp.close()

    extracted_text = ""
    try:
        safe_path = tmp_path.replace('"', "")
        ps_script = f"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name.StartsWith("IAsyncOperation") }})[0]
function Await($WinRtTask, $ResultType) {{
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync("{safe_path}")) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -ne $engine) {{
    $ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    Write-Output $ocr.Text
}}
"""
        encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-EncodedCommand", encoded],
            capture_output=True,
            text=True,
            timeout=20,
        )
        extracted_text = proc.stdout.strip()
    except Exception as exc:
        print(f"[Agent 1] Local OCR notice: {exc}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    visual_context = (
        f"Uploaded {img_format} visual asset ({width}x{height} px); "
        + (
            "textual content extracted via local optical character recognition."
            if extracted_text
            else "no machine-readable text detected in image pixels."
        )
    )
    return {
        "extracted_text": extracted_text,
        "visual_context": visual_context,
    }


def _local_extract_claims(text: str) -> Dict[str, Any]:
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    raw_sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized) if len(s.strip()) > 10
    ]
    if not raw_sentences and normalized:
        raw_sentences = [normalized]

    key_claims = raw_sentences[:4]

    # Extract named entities & acronyms while skipping common sentence starters.
    ignore_tokens = {
        "The", "A", "An", "In", "On", "At", "To", "For", "Of", "With", "By", "From",
        "This", "That", "These", "Those", "It", "Its", "They", "We", "He", "She",
        "According", "Breaking", "Shocking", "Report", "Reports", "Update", "News",
    }
    raw_entities = re.findall(
        r"\b(?:[A-Z]{2,}(?:\s+[A-Z]{2,})*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b",
        normalized,
    )
    entities: List[str] = []
    seen_ent = set()
    for ent in raw_entities:
        clean_ent = ent.strip()
        if clean_ent in ignore_tokens or len(clean_ent) < 2:
            continue
        if clean_ent.lower() not in seen_ent:
            seen_ent.add(clean_ent.lower())
            entities.append(clean_ent)
        if len(entities) >= 8:
            break

    date_matches = re.findall(
        r"\b(?:\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{2,4}"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?"
        r"|(?:19|20)\d{2}|next week|last week|yesterday|today|tomorrow|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        normalized,
        flags=re.IGNORECASE,
    )
    dates = list(dict.fromkeys(d.strip() for d in date_matches if d.strip()))[:5]

    loc_matches = re.findall(
        r"\b(?:in|at|from|across|near)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
        normalized,
    )
    locations = list(dict.fromkeys(l.strip() for l in loc_matches if l.strip()))[:5]

    summary = key_claims[0][:240] if key_claims else "No verifiable claim text provided."
    return {
        "cleaned_text": normalized,
        "key_claims": key_claims,
        "entities": entities,
        "dates": dates,
        "locations": locations,
        "input_summary": summary,
    }


def _local_linguistic_analysis(text: str, baseline: Dict[str, Any]) -> Dict[str, Any]:
    lower = text.lower()
    words = re.findall(r"\b\w+\b", text)
    word_count = max(len(words), 1)

    sensational_hits = [t for t in SENSATIONAL_TERMS if t in lower]
    attribution_hits = [t for t in ATTRIBUTION_TERMS if t in lower]
    excl_count = text.count("!")
    question_hook = text.count("?")
    all_caps_words = [
        w for w in re.findall(r"\b[A-Z]{3,}\b", text) if w not in {"NASA", "WHO", "CDC", "FBI", "CIA", "UN", "US", "UK", "EU", "AI"}
    ]
    percent_extremes = re.findall(r"\b(?:9\d|100)%\b", text)

    sensational_raw = (
        len(sensational_hits) * 18.0
        + min(excl_count * 11.0, 28.0)
        + min(len(all_caps_words) * 10.0, 25.0)
        + len(percent_extremes) * 9.0
        + (7.0 if question_hook > 0 and word_count < 25 else 0.0)
    )
    if len(attribution_hits) >= 2:
        sensational_raw -= 14.0
    elif len(attribution_hits) == 1:
        sensational_raw -= 6.0

    sensationalism_score = _clamp(sensational_raw + 14.0, 8.0, 96.0)

    # Compute neural-stylometric risk score from framing, attribution, and baseline clues.
    attribution_penalty = 20.0 if not attribution_hits else (8.0 if len(attribution_hits) == 1 else 0.0)
    neural_risk = _clamp(
        0.72 * sensationalism_score + attribution_penalty + (4.0 if word_count < 20 and not attribution_hits else 0.0),
        10.0,
        96.0,
    )

    if sensationalism_score >= 55 or excl_count >= 2 or len(all_caps_words) >= 2:
        clickbait_framing = "High — dramatic or urgency-driven framing detected"
    elif sensationalism_score >= 30:
        clickbait_framing = "Moderate — assertive headline phrasing"
    else:
        clickbait_framing = "Low — measured informational structure"

    if sensational_hits:
        emotional_manipulation = f"Elevated — triggers detected ({', '.join(sensational_hits[:3])})"
    else:
        emotional_manipulation = "Low — neutral tone without strong emotional hooks"

    if len(attribution_hits) >= 2:
        attribution_quality = f"Strong — cites attribution cues ({', '.join(attribution_hits[:3])})"
    elif len(attribution_hits) == 1:
        attribution_quality = f"Moderate — partial attribution ({attribution_hits[0]})"
    else:
        attribution_quality = "Weak — lacks verifiable primary source citations"

    red_flags: List[str] = []
    if sensational_hits:
        red_flags.append(f"Sensational lexicon: {', '.join(sensational_hits[:4])}")
    if excl_count > 0 or all_caps_words:
        red_flags.append(f"Formatting emphasis ({excl_count} exclamation marks, {len(all_caps_words)} all-caps words)")
    if not attribution_hits:
        red_flags.append("No primary institutional or journalistic source attribution markers")
    if baseline["label"] == "FAKE" and baseline["risk_score"] >= 60:
        red_flags.append(f"TF-IDF statistical profile aligns with historical misinformation ({baseline['risk_score']}%)")
    if not red_flags:
        red_flags.append("No major stylometric or clickbait anomalies detected")

    summary = (
        f"Stylometric evaluation recorded a sensationalism index of {round(sensationalism_score, 1)}/100 "
        f"with {attribution_quality.split(' — ')[0].lower()} source attribution, paired with a "
        f"statistical TF-IDF baseline classification of {baseline['label']} ({baseline['risk_score']}% risk)."
    )

    return {
        "sensationalism_score": round(sensationalism_score, 1),
        "clickbait_framing": clickbait_framing,
        "emotional_manipulation": emotional_manipulation,
        "attribution_quality": attribution_quality,
        "red_flags": red_flags,
        "neural_risk_score": round(neural_risk, 1),
        "analysis_summary": summary,
    }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _is_credible_domain(domain: str) -> bool:
    clean = domain.lower().lstrip("www.")
    if clean in CREDIBLE_DOMAIN_HINTS:
        return True
    if clean.endswith((".gov", ".edu", ".int")):
        return True
    return any(clean.endswith("." + hint) for hint in CREDIBLE_DOMAIN_HINTS)


def _is_fact_check_source(source: Dict[str, Any]) -> bool:
    domain = source.get("domain", "").lower()
    url = source.get("url", "").lower()
    if any(domain == fc or domain.endswith("." + fc) for fc in FACT_CHECK_DOMAINS):
        return True
    return any(tok in url for tok in ("factcheck", "fact-check", "hoax-alert", "/hoax/"))


def agent1_claim_extractor(state: PipelineState) -> PipelineState:
    """Agent 1: Input & Visual Claim Extractor Agent."""
    input_type = state.get("input_type", "text")
    api_key = state.get("llm_api_key", "")
    llm_available = False
    data: Optional[Dict[str, Any]] = None

    system_prompt = (
        "You are Agent 1 (Input & Visual Claim Extractor) in an academic "
        "Multi-Agent Verification Engine. Return ONLY a valid JSON object with keys: "
        '"cleaned_text" (string), '
        '"visual_context" (string), '
        '"key_claims" (array of 1 to 4 atomic verifiable factual claim strings), '
        '"entities" (array of key people/organizations/institutions), '
        '"dates" (array of dates/timeframes mentioned), '
        '"locations" (array of locations/countries/cities mentioned), '
        '"input_summary" (1-2 sentence factual summary of the submission).'
    )

    if api_key:
        if input_type == "image" and state.get("image_bytes"):
            data_uri = _prepare_image_data_uri(
                state["image_bytes"], state.get("image_mime", "image/jpeg")
            )
            human_msg = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            "Perform accurate OCR transcription of all visible text in this news "
                            "screenshot, social media forward, or newspaper clipping. Describe the "
                            "visual layout/context in 'visual_context', put the full transcribed text "
                            "in 'cleaned_text', and extract verifiable claims, entities, dates, and locations."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ]
            )
        else:
            raw_text = (state.get("raw_text") or "").strip()
            human_msg = HumanMessage(
                content=(
                    "Clean and normalize the following news submission without altering its factual "
                    "assertions, set 'visual_context' to 'Text submission (no image provided)', "
                    "and extract verifiable claims, entities, dates, and locations.\n\n"
                    f"SUBMISSION:\n{raw_text}"
                )
            )
        data = _try_invoke_llm(api_key, [SystemMessage(content=system_prompt), human_msg])
        if data is not None:
            llm_available = True

    if data is None:
        if input_type == "image" and state.get("image_bytes"):
            ocr_res = _windows_ocr_extract(state["image_bytes"])
            raw_extracted = ocr_res["extracted_text"]
            local_data = _local_extract_claims(raw_extracted)
            local_data["visual_context"] = ocr_res["visual_context"]
            data = local_data
        else:
            data = _local_extract_claims(state.get("raw_text") or "")
            data["visual_context"] = "Text submission (no image provided)"

    cleaned_text = str(data.get("cleaned_text") or state.get("raw_text") or "").strip()
    key_claims = [str(c).strip() for c in data.get("key_claims", []) if str(c).strip()]
    if not key_claims and cleaned_text:
        key_claims = [cleaned_text[:280]]

    entities = [str(e).strip() for e in data.get("entities", []) if str(e).strip()]
    dates = [str(d).strip() for d in data.get("dates", []) if str(d).strip()]
    locations = [str(l).strip() for l in data.get("locations", []) if str(l).strip()]
    visual_context = str(data.get("visual_context") or "Text submission").strip()
    input_summary = str(data.get("input_summary") or cleaned_text[:220]).strip()

    trace_entry = {
        "agent_number": 1,
        "agent_name": "Input & Visual Claim Extractor Agent",
        "role": "OCR, Text Normalization & Claim Decomposition",
        "status": "Completed",
        "summary": input_summary,
        "details": {
            "Mode": "Multimodal Image OCR & Context Extraction"
            if input_type == "image"
            else "Text Normalization & Entity Extraction",
            "Visual Context": visual_context if input_type == "image" else "N/A (Text Input)",
            "Extracted Claims": key_claims or ["No readable claims extracted"],
            "Entities": entities or ["None explicitly named"],
            "Dates & Locations": (dates + locations) or ["Not specified"],
        },
    }

    trace = list(state.get("agent_trace") or [])
    trace.append(trace_entry)

    return {
        "llm_available": llm_available,
        "cleaned_text": cleaned_text,
        "visual_context": visual_context,
        "key_claims": key_claims,
        "entities": entities,
        "dates": dates,
        "locations": locations,
        "input_summary": input_summary,
        "agent_trace": trace,
    }


def agent2_linguistic_detector(state: PipelineState) -> PipelineState:
    """Agent 2: Linguistic & Pattern Detection Agent."""
    cleaned_text = state.get("cleaned_text", "")
    baseline = _BASELINE_DETECTOR.score(cleaned_text)
    data: Optional[Dict[str, Any]] = None

    if state.get("llm_available") and state.get("llm_api_key"):
        system_prompt = (
            "You are Agent 2 (Linguistic & Pattern Detection Agent) in a Neural NLP & "
            "Fact-Verification System. Evaluate the submission for sensationalism, clickbait "
            "framing, emotional manipulation, anonymous or missing attribution, and structural "
            "credibility cues. Return ONLY a valid JSON object with keys: "
            '"sensationalism_score" (number 0-100), '
            '"clickbait_framing" (string), '
            '"emotional_manipulation" (string), '
            '"attribution_quality" (string), '
            '"red_flags" (array of 1 to 5 concise pattern strings), '
            '"neural_risk_score" (number 0-100), '
            '"analysis_summary" (2-3 sentence assessment).'
        )
        human_prompt = (
            f"Cleaned Text:\n{cleaned_text}\n\n"
            f"Visual/Source Context:\n{state.get('visual_context', 'N/A')}\n\n"
            f"Statistical TF-IDF Baseline Output: Label={baseline['label']}, "
            f"Baseline Risk={baseline['risk_score']}/100 (margin={baseline['margin']})"
        )
        data = _try_invoke_llm(
            state["llm_api_key"],
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
        )

    if data is None:
        data = _local_linguistic_analysis(cleaned_text, baseline)

    sensationalism_score = _clamp(float(data.get("sensationalism_score", 45.0)), 0.0, 100.0)
    neural_risk_score = _clamp(float(data.get("neural_risk_score", 50.0)), 0.0, 100.0)

    word_count = len(cleaned_text.split())
    if baseline["label"] == "UNAVAILABLE":
        combined_risk = neural_risk_score
    elif word_count < 15:
        combined_risk = (0.75 * neural_risk_score) + (0.25 * baseline["risk_score"])
    else:
        combined_risk = (0.60 * neural_risk_score) + (0.40 * baseline["risk_score"])

    detection_risk_score = round(_clamp(combined_risk, 1.0, 99.0), 1)
    red_flags = [str(f).strip() for f in data.get("red_flags", []) if str(f).strip()]
    clickbait_framing = str(data.get("clickbait_framing") or "Evaluated").strip()
    emotional_manipulation = str(data.get("emotional_manipulation") or "Evaluated").strip()
    attribution_quality = str(data.get("attribution_quality") or "Evaluated").strip()
    linguistic_summary = str(
        data.get("analysis_summary")
        or "Linguistic structure and statistical baseline risk patterns evaluated."
    ).strip()

    trace_entry = {
        "agent_number": 2,
        "agent_name": "Linguistic & Pattern Detection Agent",
        "role": "Stylometric Analysis & Statistical Baseline Scoring",
        "status": "Completed",
        "summary": linguistic_summary,
        "details": {
            "Detection Risk Score": f"{detection_risk_score}%",
            "Baseline Classifier": f"{baseline['label']} ({baseline['risk_score']}% statistical risk)",
            "Sensationalism Index": f"{round(sensationalism_score, 1)} / 100",
            "Clickbait & Framing": clickbait_framing,
            "Emotional Manipulation": emotional_manipulation,
            "Attribution Quality": attribution_quality,
            "Observed Patterns": red_flags or ["No major linguistic anomalies detected"],
        },
    }

    trace = list(state.get("agent_trace") or [])
    trace.append(trace_entry)

    return {
        "baseline_label": baseline["label"],
        "baseline_risk_score": baseline["risk_score"],
        "baseline_margin": baseline["margin"],
        "sensationalism_score": round(sensationalism_score, 1),
        "clickbait_framing": clickbait_framing,
        "emotional_manipulation": emotional_manipulation,
        "attribution_quality": attribution_quality,
        "red_flags": red_flags,
        "neural_risk_score": round(neural_risk_score, 1),
        "detection_risk_score": detection_risk_score,
        "linguistic_summary": linguistic_summary,
        "agent_trace": trace,
    }


def _build_local_queries(state: PipelineState) -> List[str]:
    claims = state.get("key_claims") or []
    entities = state.get("entities") or []
    cleaned = state.get("cleaned_text") or ""

    seed = claims[0] if claims else cleaned
    content_words = [
        w for w in re.findall(r"\b[A-Za-z0-9'-]+\b", seed)
        if w.lower() not in STOPWORDS and len(w) > 2
    ]
    q1 = " ".join(content_words[:14]).strip() or seed[:120].strip()

    ent_part = " ".join(entities[:4]).strip()
    topic_part = " ".join(content_words[:8]).strip()
    q2 = f"{ent_part} {topic_part} fact check".strip() if (ent_part or topic_part) else ""

    queries = [q for q in (q1, q2) if q]
    return list(dict.fromkeys(queries))[:3]


def agent3_web_verifier(state: PipelineState) -> PipelineState:
    """Agent 3: Live Web Verification Agent."""
    claims = state.get("key_claims") or []
    entities = state.get("entities") or []
    dates = state.get("dates") or []
    locations = state.get("locations") or []

    queries: List[str] = []
    if state.get("llm_available") and state.get("llm_api_key"):
        system_prompt = (
            "You are Agent 3 (Live Web Verification Agent). Convert the extracted claims "
            "into 2 to 3 concise, neutral web search queries designed to locate primary "
            "news reporting or fact-check records. Return ONLY a JSON object with key "
            '"queries" (array of 2 or 3 query strings under 16 words each).'
        )
        human_prompt = (
            f"Claims: {json.dumps(claims)}\n"
            f"Entities: {json.dumps(entities)}\n"
            f"Dates: {json.dumps(dates)}\n"
            f"Locations: {json.dumps(locations)}"
        )
        data = _try_invoke_llm(
            state["llm_api_key"],
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
        )
        if data:
            queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:3]

    if not queries:
        queries = _build_local_queries(state)

    search_key = state.get("search_api_key", "").strip()
    seen_urls = set()
    collected_sources: List[Dict[str, Any]] = []
    search_answers: List[str] = []

    if search_key and queries:
        tavily_client = TavilyClient(api_key=search_key)
        for query in queries:
            try:
                res = tavily_client.search(
                    query=query,
                    search_depth="advanced",
                    max_results=5,
                    include_answer=True,
                )
                if res.get("answer"):
                    search_answers.append(str(res["answer"]).strip())
                for item in res.get("results", []):
                    url = str(item.get("url") or "").strip()
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    domain = urlparse(url).netloc.lower().lstrip("www.")
                    collected_sources.append(
                        {
                            "title": str(item.get("title") or domain or url).strip(),
                            "url": url,
                            "domain": domain,
                            "snippet": str(item.get("content") or "").strip()[:360],
                            "score": round(float(item.get("score") or 0.0), 3),
                            "credible": _is_credible_domain(domain),
                        }
                    )
            except Exception as exc:
                print(f"[Agent 3] Search query warning ({query}): {exc}")

    collected_sources.sort(
        key=lambda s: (1 if s["credible"] else 0, s["score"]),
        reverse=True,
    )
    top_sources = collected_sources[:8]

    credible_count = sum(1 for s in top_sources if s["credible"])
    if not search_key:
        web_evidence_summary = "Live web search skipped because SEARCH_API_KEY is not configured in .env."
    else:
        web_evidence_summary = (
            f"Executed {len(queries)} live verification queries and retrieved "
            f"{len(top_sources)} unique web sources ({credible_count} from established "
            "news, government, academic, or fact-checking domains)."
        )
        if search_answers:
            web_evidence_summary += f" Live synthesis: {search_answers[0][:240]}"

    trace_entry = {
        "agent_number": 3,
        "agent_name": "Live Web Verification Agent",
        "role": "Real-Time Search Querying & Evidence Retrieval",
        "status": "Completed" if search_key else "Partial",
        "summary": web_evidence_summary,
        "details": {
            "Queries Executed": queries or ["None"],
            "Total Unique Sources": len(top_sources),
            "Established Outlet Matches": credible_count,
            "Top Retrieved Domains": [s["domain"] for s in top_sources[:5]]
            or ["No matching sources retrieved"],
        },
    }

    trace = list(state.get("agent_trace") or [])
    trace.append(trace_entry)

    return {
        "search_queries": queries,
        "raw_sources": top_sources,
        "search_answers": search_answers,
        "web_evidence_summary": web_evidence_summary,
        "agent_trace": trace,
    }


def _extract_factual_sentence(text: str, claim_tokens: set) -> str:
    """Pick the most claim-relevant factual sentence from a retrieved snippet or synthesis."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 20]
    if not sentences:
        return cleaned[:200].rstrip(" .,;")
    best_sent = max(
        sentences,
        key=lambda s: len(claim_tokens & set(re.findall(r"\b[A-Za-z0-9]{3,}\b", s.lower()))),
    )
    return best_sent[:210].rstrip(" .,;")


def _local_adjudicate_verdict(state: PipelineState) -> Dict[str, Any]:
    sources = state.get("raw_sources") or []
    search_answers = state.get("search_answers") or []
    detection_risk = float(state.get("detection_risk_score", 50.0))
    claims = state.get("key_claims") or [state.get("cleaned_text", "")]
    primary_claim = claims[0].strip() if claims else ""
    claims_text = " ".join(claims)
    claim_tokens = {
        w.lower()
        for w in re.findall(r"\b[A-Za-z0-9]{3,}\b", claims_text)
        if w.lower() not in STOPWORDS
    }

    if not sources:
        verdict = VERDICT_MISLEADING
        reasoning = (
            f"Live web verification found zero credible news or official records addressing "
            f"the claim that \"{primary_claim[:140]}\". "
            f"Without external corroboration or refutation, the submission remains unverified "
            f"(secondary linguistic style indicator: {detection_risk}%)."
        )
        return {
            "verdict": verdict,
            "confidence": round(_clamp(52.0 + abs(50.0 - detection_risk) * 0.35, 45.0, 74.0), 1),
            "evidence_strength": 30.0,
            "source_consensus": 25.0,
            "reasoning": reasoning,
            "supporting_urls": [],
        }

    refute_signals: List[float] = []
    corroborate_signals: List[float] = []
    refuting_urls: List[str] = []
    corroborating_urls: List[str] = []
    source_overlaps: Dict[str, float] = {}

    answer_blob = " ".join(search_answers).lower()
    answer_refute_hits = sum(1 for p in REFUTATION_PHRASES if p in answer_blob)

    for src in sources:
        blob = f"{src['title']} {src['snippet']} {src['url']}".lower()
        src_tokens = set(re.findall(r"\b[A-Za-z0-9]{3,}\b", blob))
        overlap = (
            len(claim_tokens & src_tokens) / max(len(claim_tokens), 1)
            if claim_tokens
            else 0.0
        )
        source_overlaps[src["url"]] = overlap
        rel = max(float(src.get("score", 0.3)), 0.15)
        cred_weight = 1.25 if src.get("credible") else 0.85
        fc_bonus = 1.35 if _is_fact_check_source(src) else 1.0

        refute_hits = sum(1 for p in REFUTATION_PHRASES if p in blob)
        if refute_hits > 0 or (
            _is_fact_check_source(src) and ("not " in blob or "hoax" in blob or "false" in blob)
        ):
            strength = _clamp(
                (0.45 + refute_hits * 0.15 + overlap * 0.25) * rel * cred_weight * fc_bonus,
                0.0,
                1.0,
            )
            refute_signals.append(strength)
            refuting_urls.append(src["url"])
        else:
            strength = _clamp((0.28 + overlap * 0.72) * rel * cred_weight, 0.0, 1.0)
            corroborate_signals.append(strength)
            if overlap >= 0.18:
                corroborating_urls.append(src["url"])

    avg_refute = sum(refute_signals) / len(refute_signals) if refute_signals else 0.0
    max_refute = max(refute_signals) if refute_signals else 0.0
    avg_corrob = sum(corroborate_signals) / len(corroborate_signals) if corroborate_signals else 0.0
    credible_sources = [s for s in sources if s.get("credible")]
    credible_corrob = [
        s for s in sources if s["url"] in corroborating_urls and s.get("credible")
    ]

    if len(refute_signals) >= 2 or max_refute >= 0.50 or (answer_refute_hits >= 1 and len(refute_signals) >= 1):
        verdict = VERDICT_FALSE
        supporting_urls = refuting_urls[:5]
        cited_objs = [s for s in sources if s["url"] in supporting_urls]
        lead_src = cited_objs[0]
        fact_line = _extract_factual_sentence(
            search_answers[0] if search_answers else lead_src["snippet"], claim_tokens
        )
        domains = ", ".join(dict.fromkeys(s["domain"] for s in cited_objs[:3]))
        evidence_strength = _clamp(78.0 + max_refute * 16.0 + len(refute_signals) * 2.0, 80.0, 98.0)
        source_consensus = _clamp(
            (len(refute_signals) / len(sources)) * 88.0 + answer_refute_hits * 6.0, 75.0, 98.0
        )
        confidence = round(
            _clamp(85.0 + max_refute * 8.5 + min(len(refute_signals), 4) * 1.3, 85.0, 98.6),
            1,
        )
        reasoning = (
            f"Reporting from {domains} directly contradicts the claim (\"{lead_src['title']}\"): "
            f"{fact_line}. These live verification records establish the claim as false and debunked "
            f"(secondary linguistic style risk: {detection_risk}%)."
        )
    elif (credible_corrob or (len(corroborating_urls) >= 2 and avg_corrob >= 0.30)) and len(refute_signals) == 0:
        verdict = VERDICT_TRUE
        supporting_urls = corroborating_urls[:5] or [s["url"] for s in sources[:4]]
        cited_objs = [s for s in sources if s["url"] in supporting_urls]
        lead_src = cited_objs[0]
        fact_line = _extract_factual_sentence(
            search_answers[0] if search_answers else lead_src["snippet"], claim_tokens
        )
        domains = ", ".join(dict.fromkeys(s["domain"] for s in cited_objs[:3]))
        evidence_strength = _clamp(76.0 + avg_corrob * 18.0 + len(credible_corrob) * 2.5, 80.0, 98.0)
        source_consensus = _clamp(
            (len(corroborating_urls) / len(sources)) * 85.0 + len(credible_corrob) * 4.0,
            74.0,
            97.0,
        )
        confidence = round(
            _clamp(
                85.0 + avg_corrob * 7.5 + min(len(credible_corrob), 4) * 1.6,
                85.0,
                98.6,
            ),
            1,
        )
        reasoning = (
            f"Live coverage from {domains} confirms the reported facts (\"{lead_src['title']}\"): "
            f"{fact_line}. Because independent web reporting directly corroborates the core claim, "
            f"it is verified as accurate regardless of Agent 2's secondary style score ({detection_risk}%)."
        )
    elif not credible_sources and max(source_overlaps.values(), default=0.0) < 0.25:
        verdict = VERDICT_MISLEADING
        supporting_urls = [s["url"] for s in sources[:4]]
        lead_src = sources[0]
        fact_line = _extract_factual_sentence(lead_src["snippet"], claim_tokens)
        domains = ", ".join(dict.fromkeys(s["domain"] for s in sources[:3]))
        evidence_strength = _clamp(35.0 + avg_corrob * 30.0, 30.0, 68.0)
        source_consensus = _clamp(35.0 + len(supporting_urls) * 5.0, 30.0, 65.0)
        confidence = round(_clamp(48.0 + avg_corrob * 28.0, 42.0, 79.0), 1)
        reasoning = (
            f"Search results from {domains} (\"{lead_src['title']}\": {fact_line}) do not "
            f"provide direct confirmation from established news or official sources. "
            f"With zero credible corroborating outlets found for \"{primary_claim[:120]}\", the claim remains unverified."
        )
    else:
        verdict = VERDICT_MISLEADING
        supporting_urls = (refuting_urls + corroborating_urls)[:5] or [s["url"] for s in sources[:4]]
        cited_objs = [s for s in sources if s["url"] in supporting_urls]
        lead_src = cited_objs[0]
        fact_line = _extract_factual_sentence(
            search_answers[0] if search_answers else lead_src["snippet"], claim_tokens
        )
        domains = ", ".join(dict.fromkeys(s["domain"] for s in cited_objs[:3]))
        evidence_strength = _clamp(45.0 + max(avg_corrob, avg_refute) * 32.0, 40.0, 78.0)
        source_consensus = _clamp(42.0 + len(supporting_urls) * 6.0, 38.0, 74.0)
        confidence = round(_clamp(54.0 + max(avg_corrob, avg_refute) * 24.0, 48.0, 81.5), 1)
        reasoning = (
            f"Retrieved articles from {domains} (\"{lead_src['title']}\") note: {fact_line}. "
            f"However, the available web snippets show mixed or incomplete confirmation for every detail in the submission."
        )

    return {
        "verdict": verdict,
        "confidence": confidence,
        "evidence_strength": round(evidence_strength, 1),
        "source_consensus": round(source_consensus, 1),
        "reasoning": reasoning,
        "supporting_urls": supporting_urls,
    }


def agent4_verdict_judge(state: PipelineState) -> PipelineState:
    """Agent 4: Consensus & Verdict Judge Agent."""
    sources = state.get("raw_sources") or []
    search_answers = state.get("search_answers") or []
    detection_risk = float(state.get("detection_risk_score", 50.0))
    data: Optional[Dict[str, Any]] = None

    if state.get("llm_api_key") and state.get("llm_available", True):
        compact_sources = [
            {
                "title": s["title"],
                "url": s["url"],
                "domain": s["domain"],
                "credible": s["credible"],
                "relevance_score": s["score"],
                "snippet": s["snippet"],
            }
            for s in sources
        ]
        system_prompt = (
            "You are Agent 4 (Consensus & Verdict Judge Agent) in a Multi-Agent Fake News "
            "Detection and Verification System. Evaluate factual accuracy primarily from Agent 3's "
            "live web search snippets and retrieved outlets. Treat Agent 2's TF-IDF baseline and "
            "stylometric risk score strictly as a secondary linguistic style indicator—it MUST NEVER "
            "override live factual confirmation or debunking from Agent 3's web sources.\n\n"
            "Choose strictly ONE verdict:\n"
            f'- "{VERDICT_TRUE}": Retrieved web sources confirm the core facts.\n'
            f'- "{VERDICT_FALSE}": Retrieved web sources debunk, refute, or contradict the core facts.\n'
            f'- "{VERDICT_MISLEADING}": Zero credible corroborating/debunking sources exist, or evidence is genuinely absent/out-of-context.\n\n'
            "Return ONLY a valid JSON object with keys:\n"
            '"verdict" (exact string above),\n'
            '"confidence" (realistic dynamic number between 85.0 and 99.0 when corroborated or clearly debunked; below 85.0 when unverified),\n'
            '"evidence_strength" (number 0-100),\n'
            '"source_consensus" (number 0-100),\n'
            '"reasoning" (a custom, factual 2-sentence explanation specific to this exact news claim citing what the retrieved news outlets actually reported),\n'
            '"supporting_urls" (array of URLs copied verbatim from the provided retrieved sources).'
        )
        human_prompt = (
            f"Extracted Claims (Agent 1): {json.dumps(state.get('key_claims', []))}\n"
            f"Claim Context Summary: {state.get('input_summary', '')}\n\n"
            f"Retrieved Tavily Live Synthesis: {json.dumps(search_answers)}\n"
            f"Retrieved Tavily Web Sources & Snippets (Agent 3):\n{json.dumps(compact_sources, indent=2)}\n\n"
            f"Secondary Linguistic Style Indicator Only (Agent 2 — DO NOT override web evidence): "
            f"Style Risk={detection_risk}/100, TF-IDF Baseline={state.get('baseline_label', 'N/A')} "
            f"({state.get('baseline_risk_score', 50.0)}%), Summary={state.get('linguistic_summary', '')}"
        )
        data = _try_invoke_llm(
            state["llm_api_key"],
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)],
        )

    if data is None:
        data = _local_adjudicate_verdict(state)

    raw_verdict = str(data.get("verdict") or VERDICT_MISLEADING).upper().strip()
    if raw_verdict == VERDICT_TRUE or (
        ("TRUE" in raw_verdict or "VERIFIED" in raw_verdict)
        and "UNVERIFIED" not in raw_verdict
        and "FALSE" not in raw_verdict
    ):
        verdict = VERDICT_TRUE
        badge_class = "verdict-true"
    elif "FALSE" in raw_verdict or "FAKE" in raw_verdict:
        verdict = VERDICT_FALSE
        badge_class = "verdict-false"
    else:
        verdict = VERDICT_MISLEADING
        badge_class = "verdict-misleading"

    evidence_strength = _clamp(float(data.get("evidence_strength", 45.0)), 0.0, 100.0)
    source_consensus = _clamp(float(data.get("source_consensus", 45.0)), 0.0, 100.0)

    valid_url_map = {s["url"]: s for s in sources}
    cited_urls = [
        u for u in data.get("supporting_urls", []) if isinstance(u, str) and u in valid_url_map
    ]
    verified_sources = [valid_url_map[u] for u in cited_urls]
    if not verified_sources:
        verified_sources = sources[:5]

    credible_hits = sum(1 for s in verified_sources if s.get("credible"))
    avg_relevance = (
        sum(float(s.get("score", 0.0)) for s in verified_sources) / len(verified_sources)
        if verified_sources
        else 0.0
    )
    relevance_component = _clamp(avg_relevance * 100.0, 0.0, 100.0)
    llm_conf = data.get("confidence")

    if verdict == VERDICT_TRUE:
        if not sources:
            verdict = VERDICT_MISLEADING
            badge_class = "verdict-misleading"
            raw_conf = 52.0
        else:
            evidence_cal = (
                0.45 * evidence_strength
                + 0.30 * source_consensus
                + 0.25 * relevance_component
                + min(credible_hits * 2.0, 8.0)
            )
            if llm_conf is not None:
                raw_conf = 0.65 * float(llm_conf) + 0.35 * evidence_cal
            else:
                raw_conf = evidence_cal
            raw_conf = _clamp(raw_conf, 85.0, 99.0)
    elif verdict == VERDICT_FALSE:
        if not sources:
            verdict = VERDICT_MISLEADING
            badge_class = "verdict-misleading"
            raw_conf = 54.0
        else:
            evidence_cal = (
                0.45 * evidence_strength
                + 0.30 * source_consensus
                + 0.25 * relevance_component
                + min(credible_hits * 2.0, 8.0)
            )
            if llm_conf is not None:
                raw_conf = 0.65 * float(llm_conf) + 0.35 * evidence_cal
            else:
                raw_conf = evidence_cal
            raw_conf = _clamp(raw_conf, 85.0, 99.0)
    else:
        evidence_cal = (
            0.40 * evidence_strength
            + 0.35 * source_consensus
            + 0.25 * relevance_component
        )
        if llm_conf is not None:
            raw_conf = 0.60 * float(llm_conf) + 0.40 * evidence_cal
        else:
            raw_conf = evidence_cal
        raw_conf = _clamp(raw_conf, 25.0, 83.5)

    confidence = round(raw_conf, 1)
    reasoning = str(
        data.get("reasoning")
        or "Live web evidence could not be conclusively matched to the submitted claim."
    ).strip()

    trace_entry = {
        "agent_number": 4,
        "agent_name": "Consensus & Verdict Judge Agent",
        "role": "Cross-Agent Evidence Synthesis & Final Adjudication",
        "status": "Completed",
        "summary": reasoning,
        "details": {
            "Final Verdict": verdict,
            "Dynamic Confidence": f"{confidence}%",
            "Evidence Strength": f"{round(evidence_strength, 1)} / 100",
            "Source Consensus": f"{round(source_consensus, 1)} / 100",
            "Secondary Style Indicator": f"{detection_risk}% linguistic risk (non-overriding)",
            "Cited Web Sources": len(verified_sources),
        },
    }

    trace = list(state.get("agent_trace") or [])
    trace.append(trace_entry)

    return {
        "verdict": verdict,
        "badge_class": badge_class,
        "confidence": confidence,
        "explanation": reasoning,
        "verified_sources": verified_sources,
        "agent_trace": trace,
    }


def _build_workflow():
    graph = StateGraph(PipelineState)
    graph.add_node("agent1_claim_extractor", agent1_claim_extractor)
    graph.add_node("agent2_linguistic_detector", agent2_linguistic_detector)
    graph.add_node("agent3_web_verifier", agent3_web_verifier)
    graph.add_node("agent4_verdict_judge", agent4_verdict_judge)

    graph.set_entry_point("agent1_claim_extractor")
    graph.add_edge("agent1_claim_extractor", "agent2_linguistic_detector")
    graph.add_edge("agent2_linguistic_detector", "agent3_web_verifier")
    graph.add_edge("agent3_web_verifier", "agent4_verdict_judge")
    graph.add_edge("agent4_verdict_judge", END)
    return graph.compile()


_COMPILED_GRAPH = _build_workflow()


def run_verification_pipeline(
    input_type: str,
    raw_text: str = "",
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
) -> VerificationResult:
    """Execute the 4-agent verification graph for text or image news inputs."""
    load_dotenv(BASE_DIR / ".env", override=True)
    llm_api_key = os.getenv("LLM_API_KEY", "").strip()
    search_api_key = os.getenv("SEARCH_API_KEY", "").strip()

    if input_type == "text" and not raw_text.strip():
        return {
            "verdict": VERDICT_MISLEADING,
            "badge_class": "verdict-misleading",
            "confidence": 0.0,
            "explanation": "Please enter a news headline, paragraph, or article before running verification.",
            "detection_risk_score": 0.0,
            "agent_trace": [],
            "verified_sources": [],
            "extracted_claims": [],
            "extracted_text": "",
            "error_message": "Empty text submission.",
        }

    if input_type == "image" and not image_bytes:
        return {
            "verdict": VERDICT_MISLEADING,
            "badge_class": "verdict-misleading",
            "confidence": 0.0,
            "explanation": "Please upload a valid news screenshot, clipping, or image file.",
            "detection_risk_score": 0.0,
            "agent_trace": [],
            "verified_sources": [],
            "extracted_claims": [],
            "extracted_text": "",
            "error_message": "No image file provided.",
        }

    try:
        final_state = _COMPILED_GRAPH.invoke(
            {
                "input_type": input_type,
                "raw_text": raw_text,
                "image_bytes": image_bytes,
                "image_mime": image_mime,
                "llm_api_key": llm_api_key,
                "search_api_key": search_api_key,
                "agent_trace": [],
            }
        )
        return {
            "verdict": final_state.get("verdict", VERDICT_MISLEADING),
            "badge_class": final_state.get("badge_class", "verdict-misleading"),
            "confidence": float(final_state.get("confidence", 50.0)),
            "explanation": final_state.get("explanation", ""),
            "detection_risk_score": float(final_state.get("detection_risk_score", 50.0)),
            "agent_trace": final_state.get("agent_trace", []),
            "verified_sources": final_state.get("verified_sources", []),
            "extracted_claims": final_state.get("key_claims", []),
            "extracted_text": final_state.get("cleaned_text", raw_text),
            "error_message": None,
        }
    except Exception as exc:
        print(f"[VerificationPipeline] Execution error: {exc}")
        return {
            "verdict": VERDICT_MISLEADING,
            "badge_class": "verdict-misleading",
            "confidence": 0.0,
            "explanation": (
                "An error occurred while executing the Multi-Agent Verification Engine. "
                "Please verify your input format and network connectivity."
            ),
            "detection_risk_score": 0.0,
            "agent_trace": [],
            "verified_sources": [],
            "extracted_claims": [],
            "extracted_text": raw_text,
            "error_message": "Pipeline execution error.",
        }
