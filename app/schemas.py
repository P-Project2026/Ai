from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class FridgeItem(BaseModel):
    name: str = Field(..., description="식재료명 (예: 양파, 두부)")
    quantity: Optional[float] = Field(None, description="보유 수량 (문자열 숫자 자동 변환)")
    unit: Optional[str] = Field(None, description="단위 (예: 개, g, ml, kg)")
    days_until_expiry: Optional[int] = Field(None, description="유통기한 남은 일수")
    expires_on: Optional[str] = Field(None, description="유통기한 날짜 (YYYY-MM-DD)")
    is_seasoning: Optional[bool] = Field(None, description="조미료 여부 (미전달 시 자동 판별)")


class RecommendRequest(BaseModel):
    user_query: str = Field("", description="사용자 자연어 요청")
    user_fridge: List[FridgeItem] = Field(default_factory=list, description="사용자 냉장고 식재료 목록")
    candidate_k: int = Field(30, ge=5, le=100)
    top_n: int = Field(5, ge=1, le=20)


class RecipeRecommendationItem(BaseModel):
    recipe_id: int
    title: str
    final_score: float
    cooking_time_min: int
    difficulty: str
    badges: List[str]
    reason: str
    matched_main: List[str]
    missing_main: List[str]
    score_breakdown: Dict[str, float]


class RecommendResponse(BaseModel):
    priority_mode: str
    weights: Dict[str, float]
    top_recipe_ids: List[int]
    recommendations: List[RecipeRecommendationItem]
    parsed_query: Dict[str, Any]
    candidate_count: int
    timing_ms: Dict[str, float]

class RecipeParseUrlRequest(BaseModel):
    url: str = Field(..., description="레시피 웹페이지 또는 유튜브 링크")


class ParsedIngredientItem(BaseModel):
    raw_name: str = Field(..., description="원문 식재료명")
    normalized_name: Optional[str] = Field(None, description="180종 마스터 표준명 (매핑 불가 시 null)")
    amount_text: str = Field("", description="원문 계량 표기 (수정 폼 표시용, 예: 1/2개, 2큰술)")
    quantity: Optional[float] = Field(None, description="표준 단위 환산 수량")
    unit: Optional[str] = Field(None, description="표준 단위 (g, ml, 개 등)")
    is_seasoning: bool = Field(False, description="양념/조미료 여부")


class ParsedRecipeData(BaseModel):
    title: str
    canonical_dish: str = ""
    servings: Optional[str] = None
    cooking_time_min: Optional[int] = None
    difficulty: Optional[str] = None
    ingredients: List[ParsedIngredientItem] = Field(default_factory=list)
    steps: List[str] = Field(default_factory=list)


class RecipeParseResponse(BaseModel):
    status: Literal["PARSED", "NOT_A_RECIPE", "LINK_ONLY"]
    source_type: Literal["URL", "IMAGE"]
    source_url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    message: str
    recipe: Optional[ParsedRecipeData] = None