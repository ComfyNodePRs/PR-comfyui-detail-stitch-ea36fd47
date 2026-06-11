from .nodes import CropWithMetadata, PasteWithMetadata, AlphaComposite
from .bfl_nodes import FluxKlein9B

NODE_CLASS_MAPPINGS = {
    "CropWithMetadata": CropWithMetadata,
    "PasteWithMetadata": PasteWithMetadata,
    "AlphaComposite": AlphaComposite,
    "FluxKlein9B": FluxKlein9B,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CropWithMetadata": "Crop with Metadata",
    "PasteWithMetadata": "Paste with Metadata",
    "AlphaComposite": "Alpha Composite",
    "FluxKlein9B": "Flux Klein 9B (BFL)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]