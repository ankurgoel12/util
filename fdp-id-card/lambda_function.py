import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List

import boto3


LOGGER = logging.getLogger()
LOGGER.setLevel(logging.INFO)

s3_client = boto3.client("s3")
textract_client = boto3.client("textract")
ses_client = boto3.client("ses", region_name=os.environ.get("SES_REGION"))


EMAIL_TO = os.environ.get("EMAIL_TO", "ankur@eicta.iitk.ac.in")
EMAIL_FROM = os.environ.get("EMAIL_FROM")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
LLM_FALLBACK_PROVIDER = os.environ.get("LLM_FALLBACK_PROVIDER", "gemini").strip().lower()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
ENABLE_AI_ANALYSIS = os.environ.get("ENABLE_AI_ANALYSIS", "false").strip().lower() == "true"
ENABLE_EMAIL = os.environ.get("ENABLE_EMAIL", "false").strip().lower() == "true"


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    LOGGER.info("Received event: %s", json.dumps(event))
    validate_event(event)

    bucket_name = event["file"]["bucket_name"]
    object_key = event["file"]["faculty_id_card"]
    user_email = event.get("user", {}).get("email", "")
    user_id = event.get("user", {}).get("id", "")

    head = s3_client.head_object(Bucket=bucket_name, Key=object_key)
    content_type = head.get("ContentType", "application/octet-stream")

    extracted_text = extract_text_from_document(bucket_name, object_key)
    llm_result = None
    llm_provider_used = None

    if ENABLE_AI_ANALYSIS:
        llm_provider_used, llm_result = analyze_with_llm(event=event, extracted_text=extracted_text)

    if ENABLE_EMAIL:
        send_email(
            subject=f"Faculty ID Card Analysis for {user_email or user_id}",
            body_text=build_email_body(
                bucket_name=bucket_name,
                object_key=object_key,
                content_type=content_type,
                user_email=user_email,
                user_id=user_id,
                extracted_text=extracted_text,
                llm_provider_used=llm_provider_used,
                llm_result=llm_result,
            ),
        )

    return {
        "statusCode": 200,
        "body": json.dumps(
            {
                "message": "Document processed successfully",
                "bucket_name": bucket_name,
                "object_key": object_key,
                "content_type": content_type,
                "ai_analysis_enabled": ENABLE_AI_ANALYSIS,
                "email_enabled": ENABLE_EMAIL,
                "llm_provider_requested": LLM_PROVIDER,
                "llm_provider_used": llm_provider_used,
                "extracted_text": extracted_text,
                "is_id_card_valid": None if not llm_result else llm_result.get("validity_flag"),
                "validity_score_percent": None if not llm_result else llm_result.get("validity_score_percent"),
                "admin_analysis": None if not llm_result else llm_result.get("admin_message"),
                "validation": llm_result,
            }
        ),
    }


def validate_event(event: Dict[str, Any]) -> None:
    required_paths = [
        ("action", event.get("action")),
        ("source", event.get("source")),
        ("requested_at", event.get("requested_at")),
        ("user.id", event.get("user", {}).get("id")),
        ("user.email", event.get("user", {}).get("email")),
        ("file.bucket_name", event.get("file", {}).get("bucket_name")),
        ("file.faculty_id_card", event.get("file", {}).get("faculty_id_card")),
    ]

    missing = [path for path, value in required_paths if not value]
    if missing:
        raise ValueError(f"Missing required event fields: {', '.join(missing)}")


def extract_text_from_document(bucket_name: str, object_key: str) -> str:
    response = textract_client.detect_document_text(
        Document={"S3Object": {"Bucket": bucket_name, "Name": object_key}}
    )

    lines: List[str] = [
        block["Text"]
        for block in response.get("Blocks", [])
        if block.get("BlockType") == "LINE" and block.get("Text")
    ]
    extracted_text = "\n".join(lines).strip()

    if not extracted_text:
        raise ValueError("Textract did not return any readable text for the document")

    return extracted_text


def analyze_with_llm(event: Dict[str, Any], extracted_text: str) -> tuple[str, Dict[str, Any]]:
    prompt = build_validation_prompt(event=event, extracted_text=extracted_text)
    providers = resolve_provider_order()
    errors: List[str] = []

    for provider in providers:
        try:
            if provider == "openai":
                return provider, call_openai(prompt)
            if provider == "gemini":
                return provider, call_gemini(prompt)
        except Exception as exc:
            LOGGER.exception("LLM provider '%s' failed", provider)
            errors.append(f"{provider}: {exc}")

    raise RuntimeError(f"All configured LLM providers failed. Attempts: {' | '.join(errors)}")


def resolve_provider_order() -> List[str]:
    supported_providers = {"openai", "gemini"}
    providers: List[str] = []

    for provider in (LLM_PROVIDER, LLM_FALLBACK_PROVIDER):
        if not provider or provider in providers:
            continue
        if provider not in supported_providers:
            raise ValueError(
                "Unsupported LLM provider configuration. "
                "Use 'openai' or 'gemini' for LLM_PROVIDER and LLM_FALLBACK_PROVIDER."
            )
        providers.append(provider)

    if not providers:
        raise ValueError("At least one LLM provider must be configured")

    return providers


def build_validation_prompt(event: Dict[str, Any], extracted_text: str) -> str:
    return f"""
You are validating a university faculty ID card extracted from OCR text.

Task:
1. Decide whether the university or institute name looks legitimate and clearly present.
2. Decide whether the card appears to belong to a faculty member, professor, lecturer, staff, or employee.
3. Flag uncertainty if the OCR text is incomplete or ambiguous.
4. Return strict JSON only.

Required JSON schema:
{{
  "validity_flag": "valid|invalid|cannot_say",
  "validity_score_percent": 0,
  "is_valid_university_name": true,
  "university_name": "string",
  "belongs_to_faculty": true,
  "faculty_confidence": "high|medium|low",
  "document_type": "string",
  "summary": "short summary for admin",
  "red_flags": ["string"],
  "recommended_action": "approve|manual_review|reject",
  "admin_message": "detailed explanation for admin email"
}}

Rules:
- `validity_flag` must be one of `valid`, `invalid`, or `cannot_say`.
- `validity_score_percent` must be an integer from 0 to 100.
- Use `cannot_say` if the OCR result is too weak or ambiguous for a confident decision.

Event:
{json.dumps(event, indent=2)}

OCR text:
\"\"\"
{extracted_text}
\"\"\"
""".strip()


def call_openai(prompt: str) -> Dict[str, Any]:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when OpenAI is configured as a provider")

    payload = {
        "model": OPENAI_MODEL,
        "input": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Return only valid JSON. Do not wrap it in markdown.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        ],
    }
    request = urllib.request.Request(
        url="https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    response_json = http_json(request)
    text = extract_openai_text(response_json)
    return parse_llm_json(text)


def call_gemini(prompt: str) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required when Gemini is configured as a provider")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "generationConfig": {"responseMimeType": "application/json"},
        "contents": [{"parts": [{"text": prompt}]}],
    }
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    response_json = http_json(request)
    text = extract_gemini_text(response_json)
    return parse_llm_json(text)


def http_json(request: urllib.request.Request) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        LOGGER.error("HTTP error from external API: %s", error_body)
        raise RuntimeError(f"LLM API request failed with status {exc.code}: {error_body}") from exc


def extract_openai_text(response_json: Dict[str, Any]) -> str:
    output = response_json.get("output", [])
    for item in output:
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                return content.get("text", "").strip()
    raise ValueError(f"Could not extract text from OpenAI response: {json.dumps(response_json)}")


def extract_gemini_text(response_json: Dict[str, Any]) -> str:
    candidates = response_json.get("candidates", [])
    for candidate in candidates:
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                return text.strip()
    raise ValueError(f"Could not extract text from Gemini response: {json.dumps(response_json)}")


def parse_llm_json(text: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned non-JSON output: {text}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"LLM returned unexpected JSON type: {text}")

    validity_flag = str(parsed.get("validity_flag", "")).strip().lower()
    if validity_flag not in {"valid", "invalid", "cannot_say"}:
        validity_flag = "cannot_say"

    raw_score = parsed.get("validity_score_percent", 0)
    try:
        validity_score_percent = int(raw_score)
    except (TypeError, ValueError):
        validity_score_percent = 0

    parsed["validity_flag"] = validity_flag
    parsed["validity_score_percent"] = max(0, min(100, validity_score_percent))
    parsed.setdefault("admin_message", parsed.get("summary", ""))
    parsed.setdefault("red_flags", [])
    parsed.setdefault("recommended_action", "manual_review")
    return parsed


def build_email_body(
    bucket_name: str,
    object_key: str,
    content_type: str,
    user_email: str,
    user_id: str,
    extracted_text: str,
    llm_provider_used: str | None,
    llm_result: Dict[str, Any] | None,
) -> str:
    return f"""
Faculty ID Card Analysis

User ID: {user_id}
User Email: {user_email}
S3 Bucket: {bucket_name}
S3 Key: {object_key}
Content Type: {content_type}
LLM Provider Requested: {LLM_PROVIDER}
LLM Provider Used: {llm_provider_used}

Analysis:
{json.dumps(llm_result, indent=2)}

Extracted Text:
{extracted_text}
""".strip()


def send_email(subject: str, body_text: str) -> None:
    if not EMAIL_FROM:
        raise ValueError("EMAIL_FROM environment variable is required for SES email delivery")

    ses_client.send_email(
        Source=EMAIL_FROM,
        Destination={"ToAddresses": [EMAIL_TO]},
        Message={
            "Subject": {"Data": subject, "Charset": "UTF-8"},
            "Body": {"Text": {"Data": body_text, "Charset": "UTF-8"}},
        },
    )
