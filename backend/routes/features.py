"""Decoupled novelty feature mapping route for Avatar, Visual, Voice, and Wheelchair."""

from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from ..config import SEVEN_CLASS_LABELS
from ..schemas import FeatureActionResponse

router = APIRouter(tags=["Features"])

FEATURE_ACTION_MAP: Dict[str, Dict[str, Any]] = {
    "Left Fist": {
        "avatar": {
            "animation": "left_fist_clench",
            "label": "Left Fist Clench",
            "body_part": "left_hand",
        },
        "visual": {
            "symbol": "left_fist",
            "title": "Left Fist Imagery",
            "accent_color": "#8b5cf6",
            "description": "Closing the left hand into a fist.",
        },
        "voice": {
            "spoken_text": "Left fist imagined. Turning wheelchair left.",
            "utterance_key": "left_fist",
        },
        "wheelchair": {
            "command": "LEFT",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Rotate virtual wheelchair left.",
        },
    },
    "Right Fist": {
        "avatar": {
            "animation": "right_fist_clench",
            "label": "Right Fist Clench",
            "body_part": "right_hand",
        },
        "visual": {
            "symbol": "right_fist",
            "title": "Right Fist Imagery",
            "accent_color": "#a855f7",
            "description": "Closing the right hand into a fist.",
        },
        "voice": {
            "spoken_text": "Right fist imagined. Turning wheelchair right.",
            "utterance_key": "right_fist",
        },
        "wheelchair": {
            "command": "RIGHT",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Rotate virtual wheelchair right.",
        },
    },
    "Both Fists": {
        "avatar": {
            "animation": "both_fists_clench",
            "label": "Both Fists Clench",
            "body_part": "both_hands",
        },
        "visual": {
            "symbol": "both_fists",
            "title": "Both Fists Imagery",
            "accent_color": "#c084fc",
            "description": "Closing both hands into fists.",
        },
        "voice": {
            "spoken_text": "Both fists imagined. Holding safe stop.",
            "utterance_key": "both_fists",
        },
        "wheelchair": {
            "command": "STOP",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Hold virtual wheelchair in safe neutral STOP.",
        },
    },
    "Left Hand": {
        "avatar": {
            "animation": "left_hand_raise",
            "label": "Left Hand Movement",
            "body_part": "left_hand",
        },
        "visual": {
            "symbol": "left_hand",
            "title": "Left Hand Imagery",
            "accent_color": "#6366f1",
            "description": "Imagined movement of the left hand.",
        },
        "voice": {
            "spoken_text": "Left hand imagined. Turning left.",
            "utterance_key": "left_hand",
        },
        "wheelchair": {
            "command": "LEFT",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Rotate virtual wheelchair left.",
        },
    },
    "Right Hand": {
        "avatar": {
            "animation": "right_hand_raise",
            "label": "Right Hand Movement",
            "body_part": "right_hand",
        },
        "visual": {
            "symbol": "right_hand",
            "title": "Right Hand Imagery",
            "accent_color": "#9333ea",
            "description": "Imagined movement of the right hand.",
        },
        "voice": {
            "spoken_text": "Right hand imagined. Turning right.",
            "utterance_key": "right_hand",
        },
        "wheelchair": {
            "command": "RIGHT",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Rotate virtual wheelchair right.",
        },
    },
    "Both Feet": {
        "avatar": {
            "animation": "both_feet_step",
            "label": "Both Feet Movement",
            "body_part": "both_feet",
        },
        "visual": {
            "symbol": "both_feet",
            "title": "Both Feet Imagery",
            "accent_color": "#7c3aed",
            "description": "Imagined movement of both feet.",
        },
        "voice": {
            "spoken_text": "Both feet imagined. Moving forward.",
            "utterance_key": "both_feet",
        },
        "wheelchair": {
            "command": "FORWARD",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Move virtual wheelchair forward.",
        },
    },
    "Tongue": {
        "avatar": {
            "animation": "tongue_cue",
            "label": "Tongue Motor Cue",
            "body_part": "tongue",
        },
        "visual": {
            "symbol": "tongue",
            "title": "Tongue Imagery",
            "accent_color": "#ec4899",
            "description": "Tongue-related motor imagery.",
        },
        "voice": {
            "spoken_text": "Tongue imagery detected. Stopping wheelchair.",
            "utterance_key": "tongue",
        },
        "wheelchair": {
            "command": "STOP",
            "simulation_only": True,
            "hardware_connected": False,
            "safe_default": "STOP",
            "description": "Command virtual wheelchair to STOP.",
        },
    },
}

_NORMALIZED_LOOKUP = {
    label.lower().replace("-", " ").replace("_", " "): label
    for label in SEVEN_CLASS_LABELS
}


@router.get("/features/{class_name}", response_model=FeatureActionResponse)
def get_feature_actions(class_name: str) -> FeatureActionResponse:
    """Return decoupled Avatar, Visual, Voice, and simulated Wheelchair actions for a class."""
    normalized = " ".join(class_name.lower().replace("-", " ").replace("_", " ").split())
    canonical = _NORMALIZED_LOOKUP.get(normalized)

    if canonical is None or canonical not in FEATURE_ACTION_MAP:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Unknown class '{class_name}'. Supported classes: "
                f"{', '.join(SEVEN_CLASS_LABELS)}."
            ),
        )

    mapping = FEATURE_ACTION_MAP[canonical]
    return FeatureActionResponse(
        success=True,
        predicted_class=canonical,
        class_index=SEVEN_CLASS_LABELS.index(canonical),
        avatar=mapping["avatar"],
        visual=mapping["visual"],
        voice=mapping["voice"],
        wheelchair=mapping["wheelchair"],
        disclaimer=(
            "Virtual assistive demonstration commands decoupled from EEG classification; "
            "no physical wheelchair hardware is controlled."
        ),
    )
