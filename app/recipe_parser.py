import io
import ipaddress
import json
import logging
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from app.pipeline import MODEL_CANDIDATES, SYNONYM_MAP, UNIT_SCALE_MAP

logger = logging.getLogger("recipe-ai.import")

MAX_IMAGES = 5
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 장당 최대 10MB
MAX_IMAGE_SIDE = 1600
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
BLOCKED_CRAWL_DOMAINS = ("instagram.com", "tiktok.com", "threads.net")


class _LLMIngredient(BaseModel):
    name: str = Field(..., description="식재료명 (수식어 제외, 예: 양파, 돼지고기, 진간장)")
    amount_text: str = Field("", description="원문 계량 표기 (예: 1/2개, 200g, 2큰술, 약간)")
    quantity: Optional[float] = Field(None, description="숫자 수량 (약간/적당량 등 수치화 불가 시 null)")
    unit: Optional[str] = Field(None, description="단위 (g, ml, 개, 큰술, 작은술, 컵 등)")
    is_seasoning: bool = Field(False, description="양념/조미료/소스류 여부")


class _LLMRecipeExtract(BaseModel):
    is_recipe: bool = Field(..., description="실제 요리 레시피(식재료 또는 조리 순서) 포함 여부")
    reject_reason: Optional[str] = Field(
        None, description="is_recipe가 false일 때 사용자에게 안내할 짧은 한국어 사유"
    )
    title: str = Field("", description="광고·과장 수식어를 제거한 깔끔한 요리 제목")
    canonical_dish: str = Field("", description="대표 요리명 (예: 김치찌개, 크림파스타)")
    servings: Optional[str] = Field(None, description="인분 표기 (예: 2인분), 없으면 null")
    cooking_time_min: Optional[int] = Field(None, description="예상 조리 시간(분), 알 수 없으면 null")
    difficulty: Optional[str] = Field(None, description="아무나, 초급, 중급, 고급 중 하나 또는 null")
    ingredients: List[_LLMIngredient] = Field(default_factory=list)
    steps: List[str] = Field(default_factory=list, description="잡담·광고·인사말을 제거한 순수 조리 순서 목록")


def _validate_public_url(url: str) -> str:
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("올바른 http/https 링크 주소를 입력해 주세요.")

    host = parsed.hostname or ""
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        raise ValueError("내부 주소는 불러올 수 없습니다.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("내부 네트워크 주소는 불러올 수 없습니다.")
    except ValueError as e:
        if "내부" in str(e):
            raise
        try:
            resolved = socket.gethostbyname(host)
            ip_obj = ipaddress.ip_address(resolved)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                raise ValueError("내부 네트워크 주소는 불러올 수 없습니다.")
        except socket.gaierror:
            pass
    return cleaned


def _extract_youtube_id(url: str) -> Optional[str]:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def _fetch_youtube_transcript(video_id: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        logger.warning("youtube-transcript-api 미설치로 유튜브 자막 추출을 건너뜁니다.")
        return ""

    try:
        if hasattr(YouTubeTranscriptApi, "fetch"):
            fetched = YouTubeTranscriptApi().fetch(video_id, languages=["ko", "en"])
            return " ".join(getattr(sn, "text", "") for sn in fetched)
        transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=["ko", "en"])
        return " ".join(chunk.get("text", "") for chunk in transcript)
    except Exception as e:
        logger.info("유튜브 자막 없음/추출 실패 (%s): %s", video_id, e)
        return ""


def _extract_json_ld_recipe(soup: BeautifulSoup) -> Optional[str]:
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception:
            continue
        candidates = data if isinstance(data, list) else [data]
        expanded: List[Dict[str, Any]] = []
        for obj in candidates:
            if isinstance(obj, dict):
                if isinstance(obj.get("@graph"), list):
                    expanded.extend(x for x in obj["@graph"] if isinstance(x, dict))
                else:
                    expanded.append(obj)
        for obj in expanded:
            t = obj.get("@type")
            if t == "Recipe" or (isinstance(t, list) and "Recipe" in t):
                parts: List[str] = []
                if obj.get("name"):
                    parts.append(f"제목: {obj['name']}")
                if obj.get("recipeYield"):
                    parts.append(f"분량: {obj['recipeYield']}")
                if obj.get("totalTime"):
                    parts.append(f"소요시간: {obj['totalTime']}")
                ings = obj.get("recipeIngredient") or []
                if isinstance(ings, list) and ings:
                    parts.append("재료:\n" + "\n".join(f"- {x}" for x in ings))
                inst = obj.get("recipeInstructions") or []
                step_lines: List[str] = []
                if isinstance(inst, str):
                    step_lines.append(inst)
                elif isinstance(inst, list):
                    for s in inst:
                        if isinstance(s, str):
                            step_lines.append(s)
                        elif isinstance(s, dict):
                            if s.get("text"):
                                step_lines.append(str(s["text"]))
                            elif isinstance(s.get("itemListElement"), list):
                                for sub in s["itemListElement"]:
                                    if isinstance(sub, dict) and sub.get("text"):
                                        step_lines.append(str(sub["text"]))
                if step_lines:
                    parts.append("조리순서:\n" + "\n".join(f"{i+1}. {st}" for i, st in enumerate(step_lines)))
                joined = "\n".join(parts).strip()
                if len(joined) >= 40:
                    return joined[:5000]
    return None


def _extract_og_meta(soup: BeautifulSoup) -> Tuple[str, str]:
    og_title = soup.find("meta", property="og:title")
    og_image = soup.find("meta", property="og:image")
    title = (og_title.get("content") or "").strip() if og_title else ""
    if not title and soup.title and soup.title.string:
        title = soup.title.string.strip()
    thumb = (og_image.get("content") or "").strip() if og_image else ""
    return title, thumb


def fetch_url_content(url: str) -> Tuple[str, str, str]:
    host = (urlparse(url).hostname or "").lower()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
    }

    if any(dom in host for dom in BLOCKED_CRAWL_DOMAINS):
        return "", "", ""

    yt_id = _extract_youtube_id(url)
    if yt_id:
        thumb = f"https://img.youtube.com/vi/{yt_id}/hqdefault.jpg"
        title = ""
        try:
            oembed = httpx.get(
                "https://www.youtube.com/oembed",
                params={"url": f"https://www.youtube.com/watch?v={yt_id}", "format": "json"},
                timeout=4.0,
            )
            if oembed.status_code == 200:
                title = oembed.json().get("title", "").strip()
        except Exception:
            pass

        transcript_text = _fetch_youtube_transcript(yt_id)
        desc_text = ""
        try:
            page = httpx.get(f"https://www.youtube.com/watch?v={yt_id}", headers=headers, timeout=6.0)
            m = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', page.text)
            if m:
                desc_text = json.loads(f'"{m.group(1)}"')
        except Exception:
            pass

        combined = "\n".join(
            p for p in [
                f"[영상 설명란]\n{desc_text[:2000]}" if desc_text.strip() else "",
                f"[영상 자막]\n{transcript_text[:3000]}" if transcript_text.strip() else "",
            ]
            if p
        )
        return title, thumb, combined[:4800]

    target_url = re.sub(r"://(?:www\.)?blog\.naver\.com", "://m.blog.naver.com", url)
    try:
        resp = httpx.get(target_url, headers=headers, timeout=8.0, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        logger.warning("URL 요청 실패 (%s): %s", target_url, e)
        return "", "", ""

    soup = BeautifulSoup(resp.text, "html.parser")
    title, thumb = _extract_og_meta(soup)

    ld_text = _extract_json_ld_recipe(soup)
    if ld_text:
        return title, thumb, ld_text

    container = (
        soup.select_one(".se-main-container")
        or soup.select_one("#viewTypeSelector")
        or soup.select_one("article")
        or soup.select_one("main")
        or soup.body
        or soup
    )
    for tag in container(["script", "style", "nav", "footer", "header", "aside", "noscript", "iframe"]):
        tag.decompose()

    body_text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))
    return title, thumb, body_text[:4800]


def _prepare_image_part(raw_bytes: bytes, content_type: str) -> types.Part:
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("이미지 파일 크기는 장당 10MB 이하만 업로드할 수 있습니다.")
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise ValueError("JPG, PNG, WEBP 형식의 이미지만 지원합니다.")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_IMAGE_SIDE:
            scale = MAX_IMAGE_SIDE / float(max(w, h))
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
    except Exception as e:
        raise ValueError(f"손상되었거나 읽을 수 없는 이미지입니다: {e}")


class RecipeImportParser:
    """링크 및 캡처 이미지에서 레시피를 자동 추출·정규화하는 전용 파서"""

    def __init__(
        self,
        master_names: List[str],
        seasoning_set: set[str],
        master_units: Dict[str, str],
        conversion_rules: Dict[str, Dict[str, float]],
        api_key: str = "",
    ):
        self.master_names = master_names
        self.master_set = set(master_names)
        self.seasoning_set = seasoning_set
        self.master_units = master_units
        self.conversion_rules = conversion_rules

        resolved_key = api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()
        self.client = (
            genai.Client(
                api_key=resolved_key,
                http_options=types.HttpOptions(timeout=20000),
            )
            if resolved_key
            else None
        )
        self.dead_models: set[str] = set()

    def _call_gemini(self, contents: Any) -> _LLMRecipeExtract:
        if not self.client:
            raise RuntimeError("GEMINI_API_KEY가 설정되어 있지 않아 자동 레시피 분석을 실행할 수 없습니다.")

        last_err: Optional[Exception] = None
        for model_name in MODEL_CANDIDATES:
            if model_name in self.dead_models:
                continue
            for attempt in range(2):
                try:
                    resp = self.client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=_LLMRecipeExtract,
                            temperature=0.0,
                        ),
                    )
                    return _LLMRecipeExtract.model_validate_json(resp.text)
                except Exception as e:
                    last_err = e
                    err = str(e)
                    logger.warning("Recipe import LLM failed (%s): %s", model_name, err)
                    if any(code in err for code in ("401", "403", "API_KEY_INVALID")):
                        raise RuntimeError("Gemini API 키가 유효하지 않습니다.")
                    if "404" in err or "NOT_FOUND" in err:
                        self.dead_models.add(model_name)
                        break
                    if ("503" in err or "429" in err) and attempt == 0:
                        time.sleep(0.5)
                        continue
                    break

        raise RuntimeError(f"AI 레시피 분석 요청에 실패했습니다: {last_err}")

    def _normalize_extracted(
        self,
        extracted: _LLMRecipeExtract,
        fallback_title: str = "",
    ) -> Dict[str, Any]:
        normalized_ingredients: List[Dict[str, Any]] = []

        for ing in extracted.ingredients:
            raw_name = ing.name.strip()
            if not raw_name:
                continue
            mapped = SYNONYM_MAP.get(raw_name, raw_name)
            norm_name = mapped if mapped in self.master_set else None
            is_seas = (norm_name in self.seasoning_set) if norm_name else bool(ing.is_seasoning)

            qty = ing.quantity
            unit = ing.unit.strip() if ing.unit else None
            if qty is not None and qty > 0:
                if unit in UNIT_SCALE_MAP:
                    unit, scale = UNIT_SCALE_MAP[unit]
                    qty = round(float(qty) * scale, 1)
                elif norm_name and unit and norm_name in self.conversion_rules and unit in self.conversion_rules[norm_name]:
                    factor = self.conversion_rules[norm_name][unit]
                    if factor > 0 and norm_name in self.master_units:
                        qty = round(float(qty) * factor, 1)
                        unit = self.master_units[norm_name]

            normalized_ingredients.append({
                "raw_name": raw_name,
                "normalized_name": norm_name,
                "amount_text": ing.amount_text.strip(),
                "quantity": qty,
                "unit": unit,
                "is_seasoning": is_seas,
            })

        steps = [re.sub(r"^\d+[\.\)\s]+", "", s.strip()) for s in extracted.steps if s.strip()]
        valid_diff = extracted.difficulty if extracted.difficulty in ("아무나", "초급", "중급", "고급") else "초급"

        return {
            "title": extracted.title.strip() or fallback_title or "나만의 레시피",
            "canonical_dish": extracted.canonical_dish.strip() or extracted.title.strip() or fallback_title,
            "servings": extracted.servings,
            "cooking_time_min": extracted.cooking_time_min,
            "difficulty": valid_diff,
            "ingredients": normalized_ingredients,
            "steps": steps,
        }

    def _build_extraction_instruction(self) -> str:
        return f"""제공된 텍스트 또는 캡처 이미지에서 요리 레시피 정보만 정확하게 추출해 JSON으로 반환하세요.

[표준 식재료 180종 참고 목록]
{", ".join(self.master_names)}

[규칙]
1. 브이로그 잡담, 인사말, 협찬/광고 문구, 댓글, 사이트 메뉴 텍스트는 모두 버리고 순수 식재료와 조리 순서만 남기세요.
2. 요리 레시피(식재료 또는 조리 과정)가 전혀 없는 콘텐츠(뉴스, 일상 사진, 영수증, 게임 영상 등)라면 반드시 is_recipe를 false로 설정하고 없는 레시피를 지어내지 마세요.
3. 재료명은 가급적 위 180종 표준 명칭에 맞추고('달걀'->'계란', '진간장'->'간장'), 목록에 없는 재료는 원문 재료명을 그대로 적으세요.
4. 계량 표기(amount_text)는 원문 표현(예: '1/2개', '2큰술', '약간')을 유지하고, 숫자 환산이 가능하면 quantity와 unit을 채우세요.
5. 조리 순서(steps)는 사용자가 따라 하기 쉽게 1단계씩 깔끔한 문장으로 정리하세요."""

    def parse_url(self, url: str) -> Dict[str, Any]:
        cleaned_url = _validate_public_url(url)
        title, thumb, raw_text = fetch_url_content(cleaned_url)

        if len(raw_text.strip()) < 40:
            return {
                "status": "LINK_ONLY",
                "source_type": "URL",
                "source_url": cleaned_url,
                "thumbnail_url": thumb or None,
                "message": "본문을 자동으로 불러올 수 없는 링크예요. 링크 북마크로 저장하거나 화면을 캡처해 사진으로 등록해 주세요.",
                "recipe": {
                    "title": title or "저장된 레시피 링크",
                    "canonical_dish": title or "",
                    "servings": None,
                    "cooking_time_min": None,
                    "difficulty": None,
                    "ingredients": [],
                    "steps": [],
                },
            }

        prompt = (
            f"{self._build_extraction_instruction()}\n\n"
            f"[웹페이지 제목 후보]\n{title}\n\n"
            f"[본문 텍스트]\n{raw_text}"
        )
        extracted = self._call_gemini(prompt)

        if not extracted.is_recipe or (not extracted.ingredients and not extracted.steps):
            return {
                "status": "NOT_A_RECIPE",
                "source_type": "URL",
                "source_url": cleaned_url,
                "thumbnail_url": thumb or None,
                "message": extracted.reject_reason or "해당 링크에서 요리 레시피 정보를 찾을 수 없어요.",
                "recipe": None,
            }

        recipe_data = self._normalize_extracted(extracted, fallback_title=title)
        return {
            "status": "PARSED",
            "source_type": "URL",
            "source_url": cleaned_url,
            "thumbnail_url": thumb or None,
            "message": "레시피를 불러왔어요. 내용을 확인하고 수정한 뒤 저장해 주세요.",
            "recipe": recipe_data,
        }

    def parse_images(self, image_files: List[Tuple[bytes, str]]) -> Dict[str, Any]:
        if not image_files:
            raise ValueError("최소 1장 이상의 레시피 캡처 이미지를 업로드해 주세요.")
        if len(image_files) > MAX_IMAGES:
            raise ValueError(f"이미지는 한 번에 최대 {MAX_IMAGES}장까지 업로드할 수 있습니다.")

        parts: List[Any] = [self._build_extraction_instruction()]
        for raw_bytes, content_type in image_files:
            parts.append(_prepare_image_part(raw_bytes, content_type))

        extracted = self._call_gemini(parts)

        if not extracted.is_recipe or (not extracted.ingredients and not extracted.steps):
            return {
                "status": "NOT_A_RECIPE",
                "source_type": "IMAGE",
                "source_url": None,
                "thumbnail_url": None,
                "message": extracted.reject_reason or "업로드한 사진에서 레시피 정보를 찾을 수 없어요.",
                "recipe": None,
            }

        recipe_data = self._normalize_extracted(extracted)
        return {
            "status": "PARSED",
            "source_type": "IMAGE",
            "source_url": None,
            "thumbnail_url": None,
            "message": "사진에서 레시피를 추출했어요. 내용을 확인하고 수정한 뒤 저장해 주세요.",
            "recipe": recipe_data,
        }