from __future__ import annotations

import re
from dataclasses import dataclass


IMAGERY_LEXICON: dict[str, str] = {
    "山": "distant mountains",
    "水": "flowing river",
    "江": "wide river",
    "河": "river",
    "湖": "quiet lake",
    "海": "vast sea",
    "月": "bright moon",
    "日": "sunlight",
    "云": "layered clouds",
    "雨": "fine rain",
    "雪": "falling snow",
    "风": "wind",
    "松": "pine trees",
    "竹": "bamboo",
    "梅": "plum blossoms",
    "枫叶": "a few muted red maple leaves",
    "枫": "a few muted red maple leaves",
    "荻花": "white reed flowers",
    "荻": "white reeds",
    "花": "flowers",
    "柳": "willow trees",
    "草": "grass",
    "鸟": "birds",
    "雁": "wild geese",
    "舟": "clearly visible small wooden boat",
    "船": "clearly visible small wooden boat on the river",
    "帆": "sailboat",
    "桥": "stone bridge",
    "寺": "ancient temple",
    "楼": "pavilion",
    "城": "ancient city",
    "送客": "two tiny farewell figures beside the boat",
    "人": "tiny scholar figure",
    "客": "traveler",
    "送": "farewell at the riverside",
    "酒": "wine cup on the boat",
    "渔": "fisherman",
    "沙": "sandbank",
    "烟": "mist",
    "霞": "rosy clouds",
    "秋": "autumn atmosphere",
    "春": "spring atmosphere",
    "夜": "night scene",
    "夕": "sunset glow",
}

MOOD_LEXICON: dict[str, str] = {
    "孤": "solitary and quiet",
    "独": "lonely and contemplative",
    "愁": "melancholic",
    "寒": "cold and sparse",
    "静": "peaceful",
    "闲": "leisurely",
    "远": "vast and distant",
    "归": "nostalgic",
    "别": "parting sorrow",
    "送": "farewell and parting",
    "瑟": "bleak autumn",
    "清": "clear and elegant",
}


STYLE_PRESETS: dict[str, str] = {
    "ink": (
        "monochrome Chinese ink wash, shan shui, black ink on xuan paper, "
        "layered ink wash, fine brush texture, mist, empty space, museum quality"
    ),
    "master_ink": (
        "monochrome ink wash shan shui, misty distant mountains, gray black ink on white xuan paper, "
        "dry brush, large blank space, no writing"
    ),
    "color_ink": (
        "traditional Chinese color ink painting, delicate mineral pigments, xuan paper texture, "
        "misty landscape, expressive brush strokes, elegant composition"
    ),
    "panoramic_ink": (
        "wide Chinese ink wash scroll, white xuan paper, vast negative space, "
        "pale mountains, black rocky peaks, misty valley, leafless trees, birds, red sun, red plum blossoms"
    ),
    "realistic": (
        "realistic cinematic landscape, natural lighting, high detail, atmospheric perspective, "
        "poetic composition"
    ),
}

DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, noisy, jpeg artifacts, watermark, text, signature, logo, "
    "red stamp, black stamp, artist seal, seal, calligraphy, inscription, frame, border, "
    "oversaturated, photograph, realistic photo, colorful photo, 3d render, western oil painting, "
    "cartoon, anime, deformed, bad anatomy"
)


@dataclass(slots=True)
class PromptResult:
    prompt: str
    negative_prompt: str
    imagery: list[str]
    mood: list[str]


class PoemPromptBuilder:
    """Rule-based prompt builder for Chinese poems.

    Stable Diffusion v1.5 is more reliable with English visual phrases, so the
    builder extracts Chinese poetic imagery and maps it to compact English
    scene tokens while keeping the original poem in the prompt as semantic
    context.
    """

    def __init__(
        self,
        style_preset: str = "ink",
        extra_style: str | None = None,
        negative_prompt: str | None = None,
    ) -> None:
        if style_preset not in STYLE_PRESETS:
            raise ValueError(f"Unknown style preset: {style_preset}. Choose from {list(STYLE_PRESETS)}")
        self.style_preset = style_preset
        self.extra_style = extra_style or ""
        self.negative_prompt = negative_prompt or DEFAULT_NEGATIVE_PROMPT

    def build(self, poem: str, title: str | None = None) -> PromptResult:
        clean_poem = normalize_poem(poem)
        imagery = extract_terms(clean_poem, IMAGERY_LEXICON)
        mood = extract_terms(clean_poem, MOOD_LEXICON)

        scene_limit = 5 if self.style_preset == "master_ink" else 7
        scene = ", ".join(imagery[:scene_limit]) or "poetic Chinese landscape"
        mood_text = ", ".join(mood[:3]) or "quiet, subtle, poetic"
        if self.style_preset == "master_ink":
            prompt = (
                f"{scene}, {mood_text} mood, {STYLE_PRESETS[self.style_preset]}"
            )
        else:
            prompt = (
                f"{STYLE_PRESETS[self.style_preset]}, {scene}, {mood_text} mood, "
                "ancient Chinese poem"
            )
        if self.extra_style:
            prompt = f"{prompt}, {self.extra_style}"

        return PromptResult(
            prompt=prompt,
            negative_prompt=self.negative_prompt,
            imagery=imagery,
            mood=mood,
        )


def normalize_poem(poem: str) -> str:
    poem = re.sub(r"\s+", "", poem.strip())
    poem = poem.replace("，", ", ").replace("。", ". ").replace("；", "; ").replace("：", ": ")
    poem = poem.replace("？", "? ").replace("！", "! ")
    return poem.strip()


def extract_terms(text: str, lexicon: dict[str, str]) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    matched_keys: list[str] = []
    for char, phrase in lexicon.items():
        if len(char) == 1 and any(char in matched_key for matched_key in matched_keys if len(matched_key) > 1):
            continue
        if char in text and phrase not in seen:
            terms.append(phrase)
            seen.add(phrase)
            matched_keys.append(char)
    return terms
