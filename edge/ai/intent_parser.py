"""Multilingual (vi / en / ja) rule-based intent parser on Edge."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


@dataclass
class EdgeParsedIntent:
    intent: str
    language: str
    target: Optional[str]
    action_value: Optional[bool]
    confidence: float
    valid: bool
    reason: str
    normalized_text: str


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = re.sub(r"[?!.,。、！？]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _detect_lang(norm: str) -> str:
    if re.search(r"[\u3040-\u30ff\u4e00-\u9faf]", norm):
        return "ja"
    if re.search(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", norm):
        return "vi"
    if any(k in norm for k in ("bat ", "tat ", "quat", "den", "nhiet do", "do am", "anh sang", "trang thai")):
        return "vi"
    return "en"


_RULES: list[tuple[str, Optional[str], Optional[bool], tuple[str, ...]]] = [
    (
        "turn_on_fan",
        "fan",
        True,
        (
            r"\b(bật|mở|khởi động)\b.*\bquạt\b",
            r"\bquạt\b.*\b(bật|mở)\b",
            r"\b(bat|mo)\b.*\bquat\b",
            r"\b(turn on|switch on|start|enable|open)\b.*\bfan\b",
            r"\bfan\s+(on)\b",
            r"(扇風機|先風機|ファン|せんぷうき|センプウキ).*(つけ|点け|オン|起動|回し|まわし)",
            r"(つけ|点け|オン).*(扇風機|先風機|ファン|せんぷうき|センプウキ)",
        ),
    ),
    (
        "turn_off_fan",
        "fan",
        False,
        (
            r"\b(tắt|ngắt|dừng)\b.*\bquạt\b",
            r"\bquạt\b.*\b(tắt|dừng)\b",
            r"\b(tat|dung)\b.*\bquat\b",
            r"\b(turn off|switch off|stop|disable|shut off)\b.*\bfan\b",
            r"\bfan\s+(off)\b",
            r"(扇風機|先風機|ファン|せんぷうき|センプウキ).*(けし|消し|決し|オフ|止め|とめ)",
            r"(けし|消し|決し|オフ|止め).*(扇風機|先風機|ファン|せんぷうき|センプウキ)",
        ),
    ),
    (
        "turn_on_led",
        "led",
        True,
        (
            r"\b(bật|mở)\b.*\b(đèn|led|bóng đèn)\b",
            r"\b(đèn|led)\b.*\b(bật|mở|sáng)\b",
            r"\b(bat|mo)\b.*\b(den|led)\b",
            r"\b(turn on|switch on|enable)\b.*\b(light|lights|led|lamp)\b",
            r"\b(light|led|lamp)\s+(on)\b",
            r"(電気|ライト|照明|led|でんき).*(つけ|点け|オン)",
            r"(つけ|点け|オン).*(電気|ライト|照明|led|でんき)",
        ),
    ),
    (
        "turn_off_led",
        "led",
        False,
        (
            r"\b(tắt|ngắt)\b.*\b(đèn|led|bóng đèn)\b",
            r"\b(đèn|led)\b.*\b(tắt)\b",
            r"\b(tat)\b.*\b(den|led)\b",
            r"\b(turn off|switch off|disable)\b.*\b(light|lights|led|lamp)\b",
            r"\b(light|led|lamp)\s+(off)\b",
            r"(電気|ライト|照明|証明|led|でんき).*(けし|消し|決し|オフ)",
            r"(けし|消し|決し|オフ).*(電気|ライト|照明|証明|led|でんき)",
        ),
    ),
    (
        "query_temperature",
        None,
        None,
        (
            r"\b(nhiệt độ|nhịt độ|nhịt đồ|nóng|lạnh|bao nhiêu độ)\b",
            r"\bnhiet do\b",
            r"\b(temperature|how hot|how cold|temp)\b",
            r"(温度|気温|何度|おんど|きおん)",
        ),
    ),
    (
        "query_humidity",
        None,
        None,
        (
            r"\b(độ ẩm|độ ấm|đồ ẩm|đồ ấm|ẩm)\b",
            r"\bdo am\b",
            r"\b(humidity|humid)\b",
            r"(湿度|しつど)",
        ),
    ),
    (
        "query_light",
        None,
        None,
        (
            r"\b(ánh sáng|cường độ sáng|độ sáng|lux)\b",
            r"\banh sang\b",
            r"\b(light level|brightness|luminance|lux)\b",
            r"(明るさ|照度|光|あかるさ|しょうど)",
        ),
    ),
    (
        "query_environment",
        None,
        None,
        (
            r"\b(môi trường|thông số phòng|cảm biến|tình hình phòng)\b",
            r"\b(environment|sensor|room condition|sensors)\b",
            r"(環境|センサー|部屋の状態)",
        ),
    ),
    (
        "query_device_status",
        "all",
        None,
        (
            r"\b(trạng thái|tình trạng|thiết bị|đang bật|đang tắt)\b",
            r"\btrang thai\b",
            r"\b(device status|devices status|what is on|status of)\b",
            r"(ステータス|状態|状況|ついている|消えている)",
        ),
    ),
]


def parse_intent_edge(text: str, language_hint: Optional[str] = None) -> EdgeParsedIntent:
    norm = _normalize(text)
    if not norm:
        return EdgeParsedIntent(
            intent="unknown",
            language=language_hint or "unknown",
            target=None,
            action_value=None,
            confidence=0.0,
            valid=False,
            reason="Empty transcript",
            normalized_text=norm,
        )

    lang = language_hint if language_hint in {"vi", "en", "ja"} else _detect_lang(norm)
    for intent, target, action_value, patterns in _RULES:
        for pat in patterns:
            if re.search(pat, norm):
                return EdgeParsedIntent(
                    intent=intent,
                    language=lang,
                    target=target,
                    action_value=action_value,
                    confidence=0.92,
                    valid=True,
                    reason="Matched rule pattern",
                    normalized_text=norm,
                )

    return EdgeParsedIntent(
        intent="unknown",
        language=lang,
        target=None,
        action_value=None,
        confidence=0.0,
        valid=False,
        reason="No supported smart-room command matched",
        normalized_text=norm,
    )
