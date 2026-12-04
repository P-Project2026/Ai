import logging
import os
import pickle
import re
import time
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import torch
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger("recipe-ai")

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]

SYNONYM_MAP: Dict[str, str] = {
    "달걀": "계란",
    "파": "대파",
    "진간장": "간장",
    "양조간장": "간장",
    "카놀라유": "식용유",
    "포도씨유": "식용유",
    "청고추": "풋고추",
    "붉은고추": "홍고추",
}

HIERARCHY_EXPAND_MAP: Dict[str, List[str]] = {
    "버섯": ["버섯", "새송이버섯", "표고버섯", "팽이버섯", "느타리버섯", "양송이버섯"],
    "돼지고기": [
        "돼지고기", "삼겹살", "대패삼겹살", "앞다리살", "목살",
        "돼지고기다짐육", "등갈비", "베이컨", "스팸", "햄", "소시지",
    ],
    "닭": ["닭", "닭가슴살", "닭다리살", "닭봉", "닭안심", "치킨너겟"],
    "닭고기": ["닭", "닭가슴살", "닭다리살", "닭봉", "닭안심", "치킨너겟"],
    "해산물": ["새우", "건새우", "오징어", "멸치", "명란", "참치캔", "맛살", "어묵"],
    "유제품": [
        "우유", "버터", "모짜렐라치즈", "슬라이스치즈",
        "파마산치즈", "크림치즈", "생크림", "플레인요거트",
    ],
    "치즈": ["모짜렐라치즈", "슬라이스치즈", "파마산치즈", "크림치즈"],
}

DIFFICULTY_ORDER = {"아무나": 1, "초급": 2, "중급": 3, "고급": 4}
UNIT_SCALE_MAP = {"kg": ("g", 1000.0), "l": ("ml", 1000.0), "L": ("ml", 1000.0)}


class DifficultyEnum(str, Enum):
    ANY = "아무나"
    BEGINNER = "초급"
    INTERMEDIATE = "중급"
    ADVANCED = "고급"


class AuxIntent(str, Enum):
    EXPIRY_FIRST = "EXPIRY_FIRST"
    FRIDGE_ONLY = "FRIDGE_ONLY"
    QUICK_COOK = "QUICK_COOK"
    EASY_COOK = "EASY_COOK"


class LLMQuerySchema(BaseModel):
    must_include: List[str] = Field(default_factory=list)
    excluded: List[str] = Field(default_factory=list)
    max_cooking_time: Optional[int] = None
    difficulty: Optional[DifficultyEnum] = None
    intents: List[AuxIntent] = Field(default_factory=list)
    food_query: str = ""


def josa(word: str, pair: Tuple[str, str]) -> str:
    if not word:
        return word
    last = word[-1]
    if last == ")" and len(word) >= 2:
        last = word[-2]
    if "가" <= last <= "힣":
        has_batchim = (ord(last) - 0xAC00) % 28 != 0
    elif last in ("0", "1", "3", "6", "7", "8"):
        has_batchim = True
    else:
        has_batchim = False
    return word + (pair[0] if has_batchim else pair[1])


def sanitize_ingredients(
    items: List[str],
    master_set: set[str],
    expand_hierarchy: bool = False,
) -> List[str]:
    result: List[str] = []
    for raw in items:
        norm = SYNONYM_MAP.get(raw.strip(), raw.strip())
        if expand_hierarchy and norm in HIERARCHY_EXPAND_MAP:
            for sub in HIERARCHY_EXPAND_MAP[norm]:
                if sub in master_set and sub not in result:
                    result.append(sub)
        elif norm in master_set and norm not in result:
            result.append(norm)
    return result


ALLOWED_PARTICLE_TAIL_RE = re.compile(
    r"^(?:$|[\s,.!?~·/0-9]|(?:이?랑|하고|와|과|은|는|이|가|을|를|도|만|부터|까지|에|의|로|으로|없이|빼고|말고)(?:$|[\s,.!?~·/]))"
)
NEG_TRIGGER_RE = re.compile(
    r"(?:빼(?:고|줘|주(?:세)?요?|달라|버리(?:고|면)?|면|서|도|\s|$)"
    r"|제외(?:하(?:고|면)?|해(?:줘|주(?:세)?요?)?|시켜(?:줘|주(?:세)?요?)?|한|\s|$)"
    r"|없(?:이|는|게|\s|$)|말고"
    r"|안\s*(?:먹|쓰|넣|들어)(?:어|겠|는|을|고|어서|지)?"
    r"|못\s*먹(?:어|겠|는|을|고|어서|지)?"
    r"|싫(?:어|음|다)|알레르기|알러지)"
)
CONJ_BRIDGE_RE = re.compile(r"^[\s,·/]*(?:이?랑|하고|와|과|및|그리고)?[\s,·/]*$")
PARTICLE_TAIL_RE = re.compile(r"^[은는을를도만까지\s]*$")
TIME_RE = re.compile(r"(\d+)\s*분\s*(?:이내|이하|컷|만에|안으로|미만)?")
INTENT_PATTERNS = {
    AuxIntent.EXPIRY_FIRST.value: re.compile(r"유통\s*기한|소비\s*기한|임박|상하기\s*전|빨리\s*(?:써|소진|털)|냉파|냉장고\s*파먹기"),
    AuxIntent.FRIDGE_ONLY.value: re.compile(r"집에\s*있는\s*(?:걸로|재료)|있는\s*재료로만|장\s*안\s*보고|추가\s*구매\s*없이|사지\s*않고"),
    AuxIntent.QUICK_COOK.value: re.compile(r"빨리|빠르|금방|후딱|초스피드|시간\s*없|\d+\s*분\s*(?:이내|컷|만에)"),
    AuxIntent.EASY_COOK.value: re.compile(r"귀찮|초간단|간단하|간편하|쉬운|왕초보|설거지\s*적"),
}
META_PHRASE_RE = re.compile(
    r"(?:유통\s*기한\s*임박한?\s*(?:재료|것|거)?(?:들|을|를|은|는|이|가)?|"
    r"냉장고\s*파먹기|냉파|장\s*안\s*보고|집에\s*있는\s*(?:걸로|재료로)(?:만)?|"
    r"빨리\s*만들\s*수\s*있는\s*(?:것|거)?|귀찮은데|\d+\s*분\s*(?:이내|컷|만에)로?|초간단하게)"
)


def parse_with_rules(user_query: str, master_set: set[str]) -> Dict[str, Any]:
    text = user_query.strip()
    time_m = TIME_RE.search(text)
    max_time = int(time_m.group(1)) if time_m else None

    difficulty = None
    if any(k in text for k in ["초간단", "아무나", "왕초보"]):
        difficulty = DifficultyEnum.ANY.value
    elif "초급" in text or "간단" in text:
        difficulty = DifficultyEnum.BEGINNER.value
    elif "중급" in text:
        difficulty = DifficultyEnum.INTERMEDIATE.value
    elif "고급" in text:
        difficulty = DifficultyEnum.ADVANCED.value

    intents = [name for name, pat in INTENT_PATTERNS.items() if pat.search(text)]
    vocab = sorted(master_set | set(SYNONYM_MAP) | set(HIERARCHY_EXPAND_MAP), key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, vocab)))

    entities, occupied = [], [False] * len(text)
    for m in pattern.finditer(text):
        s, e = m.start(), m.end()
        if any(occupied[s:e]) or (s > 0 and ("가" <= text[s - 1] <= "힣")):
            continue
        if not ALLOWED_PARTICLE_TAIL_RE.match(text[e:]):
            continue
        for i in range(s, e):
            occupied[i] = True
        entities.append({"raw": m.group(0), "start": s, "end": e, "neg": False})

    removal_spans = []
    for neg_m in NEG_TRIGGER_RE.finditer(text):
        neg_start, neg_end = neg_m.start(), neg_m.end()
        idx = next(
            (i for i in range(len(entities) - 1, -1, -1)
             if entities[i]["end"] <= neg_start and PARTICLE_TAIL_RE.match(text[entities[i]["end"]:neg_start])),
            None,
        )
        if idx is None:
            continue
        entities[idx]["neg"] = True
        first_idx = idx
        while first_idx > 0 and CONJ_BRIDGE_RE.match(text[entities[first_idx - 1]["end"]:entities[first_idx]["start"]]):
            entities[first_idx - 1]["neg"] = True
            first_idx -= 1
        span_end = neg_end + (1 if neg_end < len(text) and text[neg_end] in ["고", "서", "며", ",", "."] else 0)
        removal_spans.append((entities[first_idx]["start"], span_end))

    excluded = sanitize_ingredients([e["raw"] for e in entities if e["neg"]], master_set, expand_hierarchy=True)
    must_include = [
        x for x in sanitize_ingredients([e["raw"] for e in entities if not e["neg"]], master_set, expand_hierarchy=False)
        if x not in excluded
    ]

    clean_text = text
    for s, e in sorted(removal_spans, reverse=True):
        clean_text = clean_text[:s] + " " + clean_text[e:]
    clean_text = META_PHRASE_RE.sub(" ", clean_text)
    clean_text = re.sub(
        r"(?:먼저\s*)?(?:써줘|써주세요|추천해줘|추천해주세요|알려줘|알려주세요|해먹고\s*싶어|만들어\s*줘|먹을\s*거)$",
        "",
        clean_text.strip(),
    )
    clean_text = re.sub(r"\s+", " ", clean_text).strip(" ,.")

    return {
        "parser_mode": "local_rules_fallback",
        "must_include": must_include,
        "excluded": excluded,
        "max_cooking_time": max_time,
        "difficulty": difficulty,
        "intents": intents,
        "food_query": clean_text,
    }


class QueryParser:
    def __init__(self, master_names: List[str], api_key: str = ""):
        self.master_names = master_names
        self.master_set = set(master_names)
        resolved_key = api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
        self.client = (
            genai.Client(
                api_key=resolved_key,
                http_options=types.HttpOptions(timeout=4000),
            )
            if resolved_key
            else None
        )
        self.dead_models: set[str] = set()
        if not self.client:
            logger.warning("GEMINI_API_KEY가 설정되지 않아 로컬 규칙 파서로 동작합니다.")

    def parse(self, user_query: str) -> Dict[str, Any]:
        if not user_query.strip():
            return parse_with_rules("", self.master_set)

        prompt = f"""사용자 입력에서 요리 조건을 추출해 JSON으로 반환하세요.

[허용된 표준 식재료 180종]
{", ".join(self.master_names)}

[규칙]
1. must_include와 excluded에는 반드시 위 180종 목록에 있는 정확한 명칭만 넣으세요.
2. '달걀'->'계란', '파'->'대파', '진간장'->'간장' 등 동의어는 표준 명칭으로 바꾸세요.
3. '버섯 빼줘', '해산물 못 먹어'처럼 상위 분류 제외 시 관련 하위 식재료를 모두 excluded에 넣으세요.
4. 180종에 없는 식재료(예: 고수, 트러플)는 슬롯에 넣지 말고 food_query에 원문 그대로 남기세요.
5. 유통기한 임박/냉파(EXPIRY_FIRST), 추가구매 없이 냉장고 재료만 사용(FRIDGE_ONLY), 빠른 조리(QUICK_COOK), 귀찮음/초간단(EASY_COOK) 요청은 intents에 넣으세요.
6. food_query에는 맛·식감·요리종류·식사상황(해장/야식 등) 같은 순수 음식 표현만 남기고, 부정 표현이나 5번의 부가 조건만 있다면 빈 문자열("")로 두세요.

사용자 입력: {user_query}"""

        if self.client:
            for model_name in MODEL_CANDIDATES:
                if model_name in self.dead_models:
                    continue
                for attempt in range(2):
                    try:
                        response = self.client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                response_schema=LLMQuerySchema,
                                temperature=0.0,
                            ),
                        )
                        parsed = LLMQuerySchema.model_validate_json(response.text)
                        excluded = sanitize_ingredients(parsed.excluded, self.master_set, expand_hierarchy=True)
                        must_include = [
                            x for x in sanitize_ingredients(parsed.must_include, self.master_set, expand_hierarchy=False)
                            if x not in excluded
                        ]
                        return {
                            "parser_mode": model_name,
                            "must_include": must_include,
                            "excluded": excluded,
                            "max_cooking_time": parsed.max_cooking_time,
                            "difficulty": parsed.difficulty.value if parsed.difficulty else None,
                            "intents": [i.value for i in parsed.intents],
                            "food_query": parsed.food_query.strip(),
                        }
                    except Exception as e:
                        err = str(e)
                        logger.warning("Gemini parser failed (%s): %s", model_name, err)
                        if any(code in err for code in ("401", "403", "API_KEY_INVALID")):
                            return parse_with_rules(user_query, self.master_set)
                        if "404" in err or "NOT_FOUND" in err:
                            self.dead_models.add(model_name)
                            break
                        if ("503" in err or "429" in err) and attempt == 0:
                            time.sleep(0.4)
                            continue
                        break

        return parse_with_rules(user_query, self.master_set)


def normalize_fridge(
    user_fridge: List[Dict[str, Any]],
    seasoning_set: set[str],
    master_units: Dict[str, str],
    conversion_rules: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    main_map: Dict[str, Dict[str, Any]] = {}
    seas_set: set[str] = set()
    urgent_map: Dict[str, int] = {}
    today = date.today()

    for item in user_fridge:
        raw_name = str(item.get("name", "")).strip()
        name = SYNONYM_MAP.get(raw_name, raw_name)
        if not name:
            continue

        # 1. 유통기한 계산 (days_until_expiry 우선, 없으면 expires_on 날짜로 계산)
        days = item.get("days_until_expiry")
        if days is None and item.get("expires_on"):
            try:
                exp_dt = datetime.strptime(str(item["expires_on"])[:10], "%Y-%m-%d").date()
                days = (exp_dt - today).days
            except ValueError:
                days = None
        days_int = int(days) if days is not None else 999
        if days_int < 0:
            continue  # 이미 유통기한이 지난 식재료 제외

        # 2. 수량 검증 및 표준 단위 환산 (예: 양파 2개 -> 400g)
        qty = item.get("quantity")
        unit = str(item.get("unit")).strip() if item.get("unit") is not None else None
        if qty is not None:
            qty = float(qty)
            if qty <= 0:
                continue  # 수량 0 이하 제외
            if unit in UNIT_SCALE_MAP:
                unit, scale = UNIT_SCALE_MAP[unit]
                qty *= scale
            elif unit and name in conversion_rules and unit in conversion_rules[name]:
                factor = conversion_rules[name][unit]
                if factor > 0 and name in master_units:
                    qty *= factor
                    unit = master_units[name]

        # 3. 조미료 여부 판별 (백엔드 미전달 시 마스터 기준 자동 판별)
        raw_is_seas = item.get("is_seasoning")
        is_seas = bool(raw_is_seas) if raw_is_seas is not None else (name in seasoning_set)

        if is_seas:
            seas_set.add(name)
        else:
            if name not in main_map:
                main_map[name] = {"quantity": qty, "unit": unit, "days_until_expiry": days_int}
            else:
                prev = main_map[name]
                prev["days_until_expiry"] = min(prev["days_until_expiry"], days_int)
                if prev["quantity"] is not None and qty is not None and prev["unit"] == unit:
                    prev["quantity"] += qty

            if days_int <= 3:
                urgent_map[name] = min(urgent_map.get(name, 999), days_int)

    return {"main_map": main_map, "seas_set": seas_set, "urgent_map": urgent_map}


DISH_ALIAS_MAP = {
    "닭도리탕": "닭볶음탕",
    "계란말이": "달걀말이",
    "계란찜": "달걀찜",
    "계란국": "달걀국",
}


class Stage1Retriever:
    def __init__(
        self,
        recipes: List[Dict[str, Any]],
        index_path: str,
        model_name: str = "BM-K/KoSimCSE-roberta-multitask",
    ):
        self.recipes = recipes
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = SentenceTransformer(model_name, device=self.device)
        self.index = faiss.read_index(index_path)

    def _build_faiss_query(self, parsed: Dict[str, Any], fridge_info: Dict[str, Any]) -> str:
        food_query = parsed["food_query"].strip()
        must = parsed["must_include"]
        urgent_names = [k for k, _ in sorted(fridge_info["urgent_map"].items(), key=lambda x: x[1])]
        fridge_names = list(fridge_info["main_map"].keys())[:10]

        parts = []
        if food_query:
            parts.append(f"요리취향: {food_query}")
        if must:
            parts.append(f"필수재료: {', '.join(must)}")
        if not food_query:
            if urgent_names:
                parts.append(f"임박재료: {', '.join(urgent_names)}")
            if fridge_names:
                parts.append(f"보유재료: {', '.join(fridge_names)}")
        return " | ".join(parts) if parts else "집밥 간단 요리"

    def _filter_indices(self, parsed: Dict[str, Any], strict_meta: bool = True) -> set[int]:
        excluded_set = set(parsed["excluded"])
        max_time = parsed["max_cooking_time"] if strict_meta else None
        max_diff_rank = DIFFICULTY_ORDER.get(parsed["difficulty"]) if (strict_meta and parsed["difficulty"]) else None

        valid = set()
        for idx, r in enumerate(self.recipes):
            if excluded_set and (r["all_names"] & excluded_set):
                continue
            if max_time is not None and r["cooking_time_min"] > max_time:
                continue
            if max_diff_rank is not None and DIFFICULTY_ORDER.get(r["difficulty"], 2) > max_diff_rank:
                continue
            valid.add(idx)
        return valid

    def retrieve(
        self,
        parsed: Dict[str, Any],
        fridge_info: Dict[str, Any],
        target_k: int = 30,
        top_n: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        valid_indices = self._filter_indices(parsed, strict_meta=True)
        if len(valid_indices) < 8:
            valid_indices = self._filter_indices(parsed, strict_meta=False)

        fridge_main = set(fridge_info["main_map"].keys())
        urgent_set = set(fridge_info["urgent_map"].keys())
        must_set = set(parsed["must_include"])
        intents = set(parsed["intents"])
        has_food = bool(parsed["food_query"].strip())

        if AuxIntent.FRIDGE_ONLY.value in intents:
            full_match_indices = {
                idx for idx in valid_indices
                if self.recipes[idx]["main_names"]
                and set(self.recipes[idx]["main_names"]).issubset(fridge_main)
            }
            if len(full_match_indices) >= top_n:
                valid_indices = full_match_indices

        query_text = self._build_faiss_query(parsed, fridge_info)
        q_vec = self.encoder.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        search_k = min(len(self.recipes), max(target_k * 6, 300))
        scores, indices = self.index.search(q_vec, search_k)
        faiss_ordered: List[int] = []
        faiss_score_map: Dict[int, float] = {}
        for idx, sc in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            i_idx = int(idx)
            faiss_score_map[i_idx] = float(sc)
            if i_idx in valid_indices:
                faiss_ordered.append(i_idx)

        def _fridge_aux_score(idx: int) -> float:
            r = self.recipes[idx]
            r_main = set(r["main_names"])
            if not r_main:
                return 0.0
            f_hit = len(r_main & fridge_main) / len(r_main)
            u_hit = len(r_main & urgent_set) / len(urgent_set) if urgent_set else 0.0
            t_sc = max(0.0, 1.0 - max(0, r["cooking_time_min"] - 10) / 50.0)
            e_sc = {"아무나": 1.0, "초급": 0.7, "중급": 0.35, "고급": 0.0}.get(r["difficulty"], 0.5)
            score = 2.5 * f_hit + 1.5 * u_hit
            if AuxIntent.EXPIRY_FIRST.value in intents:
                score += 2.0 * u_hit
            if AuxIntent.QUICK_COOK.value in intents:
                score += 2.0 * t_sc
            if AuxIntent.EASY_COOK.value in intents:
                score += 2.0 * e_sc
            return score

        selected: Dict[int, float] = {}

        if must_set:
            exact_must = [
                idx for idx in valid_indices
                if must_set.issubset(set(self.recipes[idx]["main_names"]))
            ]
            partial_must = [
                idx for idx in valid_indices
                if idx not in exact_must and (set(self.recipes[idx]["main_names"]) & must_set)
            ]
            sort_key = (
                (lambda i: (faiss_score_map.get(i, 0.0), _fridge_aux_score(i)))
                if has_food
                else (lambda i: (_fridge_aux_score(i), faiss_score_map.get(i, 0.0)))
            )
            exact_must.sort(key=sort_key, reverse=True)
            partial_must.sort(key=sort_key, reverse=True)

            for idx in exact_must + partial_must:
                if len(selected) >= target_k:
                    break
                selected[idx] = faiss_score_map.get(idx, 0.0)

        elif has_food:
            for idx in faiss_ordered:
                if len(selected) >= target_k:
                    break
                selected[idx] = faiss_score_map.get(idx, 0.0)

        if len(selected) < target_k:
            remaining = [idx for idx in valid_indices if idx not in selected]
            remaining.sort(
                key=lambda i: (_fridge_aux_score(i), faiss_score_map.get(i, 0.0)),
                reverse=True,
            )
            for idx in remaining:
                if len(selected) >= target_k:
                    break
                selected[idx] = faiss_score_map.get(idx, 0.0)

        return [(self.recipes[idx], sc) for idx, sc in selected.items()]


def _calc_expiry_urgency(days: int) -> float:
    if days <= 0:
        return 1.0
    if days == 1:
        return 0.90
    if days == 2:
        return 0.75
    if days == 3:
        return 0.55
    return 0.0


def _format_dday(days: int) -> str:
    return "D-Day" if days <= 0 else f"D-{days}"


def _end_sentence(clause: str) -> str:
    replacements = [
        ("소진할 수 있고", "소진할 수 있어요."),
        ("들어가며", "들어가요."),
        ("만들 수 있으며", "만들 수 있어요."),
        ("보유하고 있으며", "보유하고 있어요."),
        ("잘 어울리며", "가장 잘 어울려요."),
        ("요리이며", "요리예요."),
        ("조리할 수 있으며", "조리할 수 있어요."),
        ("레시피이며", "레시피예요."),
    ]
    for old, new in replacements:
        if clause.endswith(old):
            return clause[:-len(old)] + new
    return clause + "."


def build_explanation(
    recipe: Dict[str, Any],
    matched_main: List[str],
    missing_main: List[str],
    urgent_hits: List[Tuple[str, int]],
    scores: Dict[str, float],
    weights: Dict[str, float],
    parsed: Dict[str, Any],
) -> Tuple[List[str], str]:
    badges: List[str] = []
    clauses: List[Tuple[float, str]] = []

    if urgent_hits:
        badges.append("임박 재료 소진")
    if len(missing_main) == 0 and len(matched_main) > 0:
        badges.append("재료 100% 보유")
    elif matched_main:
        badges.append(f"재료 {len(matched_main)}개 보유")

    cook_time = recipe["cooking_time_min"]
    diff = recipe["difficulty"]
    if 0 < cook_time <= 15:
        badges.append(f"{cook_time}분 완성")
    elif diff == "아무나":
        badges.append("초간단")

    if parsed["excluded"]:
        badges.append("제외 재료 반영")

    food_query = parsed["food_query"].strip()
    if food_query and scores["rerank"] >= 0.30:
        clauses.append((0.50 + 0.35 * scores["rerank"], f"요청하신 '{food_query}' 취향과 잘 어울리며"))

    must_hits = [m for m in parsed["must_include"] if m in matched_main]
    if must_hits:
        must_str = josa(", ".join(must_hits[:2]), ("이", "가"))
        clauses.append((0.48 + 0.30 * scores["must"], f"선택하신 {must_str} 주재료로 들어가며"))

    if urgent_hits and scores["exp"] > 0:
        u_str = ", ".join(f"{n}({_format_dday(d)})" for n, d in sorted(urgent_hits, key=lambda x: x[1])[:2])
        exp_boost = 0.25 if AuxIntent.EXPIRY_FIRST.value in parsed["intents"] else 0.0
        clauses.append((exp_boost + 0.35 * scores["exp"], f"유통기한이 임박한 {josa(u_str, ('을', '를'))} 바로 소진할 수 있고"))

    total_main = len(matched_main) + len(missing_main)
    if total_main > 0 and scores["main"] > 0:
        fridge_boost = 0.25 if AuxIntent.FRIDGE_ONLY.value in parsed["intents"] else 0.0
        if not missing_main:
            clauses.append((fridge_boost + 0.32 * scores["main"], "추가 장보기 없이 냉장고 재료만으로 만들 수 있으며"))
        else:
            clauses.append((
                fridge_boost + 0.28 * scores["main"],
                f"냉장고의 {', '.join(matched_main[:3])} 등을 보유하고 있으며",
            ))

    te_score = 0.5 * scores["time"] + 0.5 * scores["easy"]
    te_boost = 0.22 if (
        AuxIntent.QUICK_COOK.value in parsed["intents"] or AuxIntent.EASY_COOK.value in parsed["intents"]
    ) else 0.0
    if (te_boost + 0.20 * te_score) > 0.16:
        if 0 < cook_time <= 20 and diff in ("아무나", "초급"):
            clauses.append((te_boost + 0.20 * te_score, f"{cook_time}분 만에 만드는 {diff} 난이도 요리이며"))
        elif 0 < cook_time <= 20:
            clauses.append((te_boost + 0.20 * te_score, f"{cook_time}분 이내로 빠르게 조리할 수 있으며"))
        elif diff == "아무나":
            clauses.append((te_boost + 0.20 * te_score, "조리 과정이 간단한 레시피이며"))

    clauses.sort(key=lambda x: x[0], reverse=True)
    top_clauses = [c for _, c in clauses[:2]]

    if not top_clauses:
        reason = "현재 요청 조건과 냉장고 재료에 가장 적합한 레시피예요."
    elif len(top_clauses) == 1:
        reason = _end_sentence(top_clauses[0])
    else:
        reason = f"{top_clauses[0]} {_end_sentence(top_clauses[1])}"

    if missing_main and len(missing_main) <= 2 and food_query:
        reason += f" ({', '.join(missing_main)}만 추가하면 바로 만들 수 있어요.)"

    return badges[:3], reason


class Stage2CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        self.model = model.half().to(self.device) if self.device == "cuda" else model.to(self.device)

    @torch.inference_mode()
    def score_pairs(self, query_text: str, doc_texts: List[str], batch_size: int = 32) -> List[float]:
        all_scores: List[float] = []
        for i in range(0, len(doc_texts), batch_size):
            batch_docs = doc_texts[i : i + batch_size]
            pairs = [[query_text, doc] for doc in batch_docs]
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs, return_dict=True).logits.view(-1).float()
            all_scores.extend(torch.sigmoid(logits).cpu().tolist())
        return all_scores

    def rerank(
        self,
        candidates: List[Tuple[Dict[str, Any], float]],
        parsed: Dict[str, Any],
        fridge_info: Dict[str, Any],
        top_n: int = 5,
    ) -> Dict[str, Any]:
        if not candidates:
            return {"priority_mode": "EMPTY", "weights": {}, "top_recipe_ids": [], "recommendations": []}

        food_query = parsed["food_query"].strip()
        has_food = bool(food_query)
        must_set = set(parsed["must_include"])
        intents = set(parsed["intents"])
        is_fridge_only = AuxIntent.FRIDGE_ONLY.value in intents

        if has_food:
            ce_query_parts = [food_query]
            if parsed["must_include"]:
                ce_query_parts.append(f"필수재료: {', '.join(parsed['must_include'])}")
            ce_query = " | ".join(ce_query_parts)
            rerank_scores = self.score_pairs(ce_query, [r["doc_text"] for r, _ in candidates])
        else:
            rerank_scores = [0.0] * len(candidates)

        faiss_vals = [sc for _, sc in candidates if sc > 0]
        f_min = min(faiss_vals) if faiss_vals else 0.0
        f_max = max(faiss_vals) if faiss_vals else 1.0
        f_span = max(f_max - f_min, 1e-6)

        main_map = fridge_info["main_map"]
        seas_set = fridge_info["seas_set"]
        urgent_map = fridge_info["urgent_map"]
        urgent_urgency = {k: _calc_expiry_urgency(d) for k, d in urgent_map.items()}

        raw_items = []
        for (recipe, faiss_sc), ce_sc in zip(candidates, rerank_scores):
            matched_main, missing_main = [], []
            fulfill_sum = 0.0
            fulfill_by_name: Dict[str, float] = {}

            for item in recipe["main_items"]:
                name = item["name"]
                if name in main_map:
                    matched_main.append(name)
                    have = main_map[name]
                    req_q, have_q = item.get("quantity"), have.get("quantity")
                    if req_q and have_q and item.get("unit") == have.get("unit"):
                        ratio = min(1.0, float(have_q) / float(req_q))
                    else:
                        ratio = 1.0
                    fulfill_sum += ratio
                    fulfill_by_name[name] = ratio
                else:
                    missing_main.append(name)

            total_main = len(recipe["main_items"])
            base_main = (fulfill_sum / total_main) if total_main > 0 else 0.0
            multi_bonus = 0.08 if (len(matched_main) >= 3 and base_main >= 0.80) else 0.0
            s_main = min(1.0, base_main + multi_bonus)

            seas_names = recipe["seas_names"]
            s_seas = (
                sum(1 for s in seas_names if s in seas_set or s in main_map) / len(seas_names)
                if seas_names else 1.0
            )

            urgent_hits = [(n, urgent_map[n]) for n in matched_main if n in urgent_map]
            if urgent_hits and urgent_urgency:
                weighted_urg = [urgent_urgency[n] * fulfill_by_name.get(n, 1.0) for n, _ in urgent_hits]
                s_exp = 0.6 * max(weighted_urg) + 0.4 * (sum(weighted_urg) / len(urgent_urgency))
            else:
                s_exp = 0.0

            cook_time = recipe["cooking_time_min"]
            s_time = max(0.0, 1.0 - max(0, cook_time - 10) / 50.0)
            diff_score = {"아무나": 1.0, "초급": 0.70, "중급": 0.35, "고급": 0.0}.get(recipe["difficulty"], 0.5)
            simple_score = max(0.0, 1.0 - max(0, total_main - 3) / 7.0)
            s_easy = 0.6 * diff_score + 0.4 * simple_score

            all_must_matched = True
            if must_set:
                hit_must = len(set(recipe["main_names"]) & must_set)
                s_must = hit_must / len(must_set)
                all_must_matched = (hit_must == len(must_set))
            else:
                s_must = 0.0

            s_faiss_norm = (0.2 + 0.8 * ((faiss_sc - f_min) / f_span)) if faiss_sc > 0 else 0.0
            s_semantic = (0.65 * float(ce_sc) + 0.35 * s_faiss_norm) if has_food else 0.0

            raw_items.append({
                "recipe": recipe,
                "all_must_matched": all_must_matched,
                "matched_main": matched_main,
                "missing_main": missing_main,
                "urgent_hits": urgent_hits,
                "scores": {
                    "rerank": round(s_semantic, 4),
                    "ce_raw": round(float(ce_sc), 4),
                    "faiss": round(float(faiss_sc), 4),
                    "main": round(s_main, 4),
                    "seas": round(s_seas, 4),
                    "exp": round(s_exp, 4),
                    "time": round(s_time, 4),
                    "easy": round(s_easy, 4),
                    "must": round(s_must, 4),
                },
            })

        pool = raw_items
        if is_fridge_only:
            zero_missing = [x for x in pool if len(x["missing_main"]) == 0]
            if len(zero_missing) >= top_n:
                pool = zero_missing

        if must_set:
            exact_must = [x for x in pool if x["all_must_matched"]]
            if len(exact_must) >= top_n:
                pool = exact_must

        has_explicit_intent = bool(
            has_food
            or must_set
            or (intents & {
                AuxIntent.EXPIRY_FIRST.value,
                AuxIntent.QUICK_COOK.value,
                AuxIntent.EASY_COOK.value,
                AuxIntent.FRIDGE_ONLY.value,
            })
        )
        intent_alpha = 0.62 if has_explicit_intent else 0.0

        for x in pool:
            sc = x["scores"]
            intent_terms: List[Tuple[float, float]] = []
            if has_food:
                intent_terms.append((1.0, sc["rerank"]))
            if must_set:
                intent_terms.append((1.0, sc["must"]))
            if AuxIntent.FRIDGE_ONLY.value in intents:
                intent_terms.append((1.0, sc["main"]))
            if AuxIntent.EXPIRY_FIRST.value in intents:
                intent_terms.append((0.80, sc["exp"]))
            if AuxIntent.QUICK_COOK.value in intents:
                intent_terms.append((0.80, sc["time"]))
            if AuxIntent.EASY_COOK.value in intents:
                intent_terms.append((0.75, sc["easy"]))

            intent_score = (
                sum(w * v for w, v in intent_terms) / sum(w for w, _ in intent_terms)
                if intent_terms else 0.0
            )
            fridge_score = (
                0.55 * sc["main"]
                + 0.25 * sc["exp"]
                + 0.08 * sc["seas"]
                + 0.06 * sc["time"]
                + 0.06 * sc["easy"]
            )
            if len(x["matched_main"]) == 0:
                fridge_score *= 0.2

            final_score = intent_alpha * intent_score + (1.0 - intent_alpha) * fridge_score

            if is_fridge_only and x["missing_main"]:
                final_score -= 0.35 * len(x["missing_main"])
            if must_set and not x["all_must_matched"]:
                final_score -= 0.40 * (1.0 - sc["must"])

            sc["intent"] = round(intent_score, 4)
            sc["fridge"] = round(fridge_score, 4)
            x["final_score"] = final_score

        pool.sort(key=lambda x: x["final_score"], reverse=True)

        top_items, seen_dishes = [], set()
        for item in pool:
            raw_dish = item["recipe"]["canonical_dish"].strip()
            norm_dish = DISH_ALIAS_MAP.get(raw_dish, raw_dish)
            if norm_dish and norm_dish in seen_dishes:
                continue
            if norm_dish:
                seen_dishes.add(norm_dish)
            top_items.append(item)
            if len(top_items) >= top_n:
                break

        priority_mode = "INTENT_FIRST_62_FRIDGE_38" if has_explicit_intent else "FRIDGE_UTILIZATION_100"
        weights_summary = {
            "intent_tier": intent_alpha,
            "fridge_tier": round(1.0 - intent_alpha, 2),
        }

        recommendations = []
        for item in top_items:
            badges, reason = build_explanation(
                recipe=item["recipe"],
                matched_main=item["matched_main"],
                missing_main=item["missing_main"],
                urgent_hits=item["urgent_hits"],
                scores=item["scores"],
                weights=weights_summary,
                parsed=parsed,
            )
            recommendations.append({
                "recipe_id": item["recipe"]["recipe_id"],
                "title": item["recipe"]["title"],
                "final_score": round(item["final_score"], 4),
                "cooking_time_min": item["recipe"]["cooking_time_min"],
                "difficulty": item["recipe"]["difficulty"],
                "badges": badges,
                "reason": reason,
                "matched_main": item["matched_main"],
                "missing_main": item["missing_main"],
                "score_breakdown": item["scores"],
            })

        return {
            "priority_mode": priority_mode,
            "weights": weights_summary,
            "top_recipe_ids": [r["recipe_id"] for r in recommendations],
            "recommendations": recommendations,
        }


class RecipeRecommendationPipeline:
    def __init__(
        self,
        artifacts_dir: str = "artifacts",
        api_key: str = "",
        retriever_model: str = "BM-K/KoSimCSE-roberta-multitask",
        reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ):
        art_path = Path(artifacts_dir)
        meta_path = art_path / "metadata.pkl"
        index_path = art_path / "recipes.index"

        if not meta_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"아티팩트 파일을 찾을 수 없습니다: {meta_path}, {index_path}")

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)

        self.recipes: List[Dict[str, Any]] = meta["recipes"]
        self.master_names: List[str] = meta["master_names"]
        self.seasoning_set: set[str] = set(meta.get("seasoning_names", []))
        self.master_units: Dict[str, str] = meta.get("master_units", {})
        self.conversion_rules: Dict[str, Dict[str, float]] = meta.get("conversion_rules", {})

        self.parser = QueryParser(master_names=self.master_names, api_key=api_key)
        self.retriever = Stage1Retriever(
            recipes=self.recipes,
            index_path=str(index_path),
            model_name=retriever_model,
        )
        self.reranker = Stage2CrossEncoderReranker(model_name=reranker_model)

    def recommend(
        self,
        user_query: str,
        user_fridge: List[Dict[str, Any]],
        candidate_k: int = 30,
        top_n: int = 5,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        parsed = self.parser.parse(user_query)
        fridge_info = normalize_fridge(
            user_fridge,
            seasoning_set=self.seasoning_set,
            master_units=self.master_units,
            conversion_rules=self.conversion_rules,
        )
        t1 = time.perf_counter()

        candidates = self.retriever.retrieve(
            parsed, fridge_info, target_k=candidate_k, top_n=top_n
        )
        t2 = time.perf_counter()

        result = self.reranker.rerank(candidates, parsed, fridge_info, top_n=top_n)
        t3 = time.perf_counter()

        return {
            "timing_ms": {
                "total": round((t3 - t0) * 1000, 1),
                "parser": round((t1 - t0) * 1000, 1),
                "stage1_faiss": round((t2 - t1) * 1000, 1),
                "stage2_rerank": round((t3 - t2) * 1000, 1),
            },
            "parsed_query": parsed,
            "candidate_count": len(candidates),
            **result,
        }