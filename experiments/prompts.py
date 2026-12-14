"""Fixed prompt order for paired runs and signed histories."""

FAMILIES = ("instruct_pix2pix", "ledits_pp", "sdxl_inpaint")

PROMPT_BANKS = {
    "instruct_pix2pix": (
        ("Make the central subject glossy blue.", "ATTRIBUTE_CHANGE"),
        ("Give the central subject a brushed metal texture.", "MATERIAL_OR_TEXTURE_CHANGE"),
        ("Turn the central region into a watercolor painting.", "STYLE_TRANSFER"),
        ("Add warm golden-hour lighting to the central subject.", "RELIGHT_OR_RECOLOR"),
        ("Make the central subject bright red.", "ATTRIBUTE_CHANGE"),
        ("Cover the central subject with a snowy texture.", "MATERIAL_OR_TEXTURE_CHANGE"),
        ("Render the central subject as polished wood.", "MATERIAL_OR_TEXTURE_CHANGE"),
        ("Make the central subject look old and weathered.", "ATTRIBUTE_CHANGE"),
    ),
    "ledits_pp": (
        ("warm sunset illumination", "RELIGHT_OR_RECOLOR"),
        ("cool blue-hour illumination", "RELIGHT_OR_RECOLOR"),
        ("high-contrast monochrome photograph", "STYLE_TRANSFER"),
        ("vintage sepia photograph", "STYLE_TRANSFER"),
        ("soft studio lighting", "RELIGHT_OR_RECOLOR"),
        ("vivid saturated colors", "RELIGHT_OR_RECOLOR"),
        ("watercolor painting style", "STYLE_TRANSFER"),
        ("snowy winter appearance", "MATERIAL_OR_TEXTURE_CHANGE"),
    ),
    "sdxl_inpaint": (
        ("a realistic red bicycle", "REPLACE_OBJECT"),
        ("a polished silver robot", "REPLACE_OBJECT"),
        ("a bouquet of yellow sunflowers", "REPLACE_OBJECT"),
        ("a wooden sailing boat", "REPLACE_OBJECT"),
        ("a blue ceramic vase", "REPLACE_OBJECT"),
        ("a small green cactus in a pot", "REPLACE_OBJECT"),
        ("a vintage brown suitcase", "REPLACE_OBJECT"),
        ("a bright orange armchair", "REPLACE_OBJECT"),
    ),
}
