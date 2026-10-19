
# from sentry_sdk.integrations.cloud_resource_context import context_getters


# from .Swin.Swin_Decoder import build_life
# from .Swin.Swin_MOE_V1 import build_life
# from .Swin.Swin_MoE_Seg import build_life
# from .Swin.Swin_MoE_Rank import build_life
# from .Swin.Swin_MOE_V3 import build_life
# from .Swin.Swin_MOE_V4 import build_life
# from .Swin.Swin_MOE_V5 import build_life
# from .Swin.Swin_MOE_V6 import build_life
# from .Swin.Swin_MOE_V7 import build_life

def build_model(config):
    model_type = config.MODEL.TYPE
    if model_type == "SWIN_SYN":
        # from .Swin.Swin_decoder import build_life
        from .Swin.Swin_MOE_V4 import build_life
        # from .Swin.Swin_MOE_V8 import build_life
        # from .Swin.Swin_MOE_V9 import build_life
        model = build_life(
            embed_dim=config.MODEL.SWIN.EMBED_DIM,
            juery_nums = config.MODEL.SWIN.JUERY_NUMS,
            num_experts = config.MODEL.SWIN.NUM_EXPERTS,
            top_k = config.MODEL.SWIN.TOP_K,
            depth = config.MODEL.SWIN.DEPTH,
            label = config.MODEL.SWIN.AUX_LABEL
        )
    elif model_type == "SWIN_AUT":
        from .Swin.Swin_MOE_V6 import build_life
        # from .Swin.Swin_MOE_V10 import build_life
        model = build_life(
            embed_dim=config.MODEL.SWIN.EMBED_DIM,
            juery_nums = config.MODEL.SWIN.JUERY_NUMS,
            num_experts = config.MODEL.SWIN.NUM_EXPERTS,
            top_k = config.MODEL.SWIN.TOP_K,
            depth = config.MODEL.SWIN.DEPTH,
            label = config.MODEL.SWIN.AUX_LABEL
        )
        
    else:
        raise NotImplementedError(f"Unkown model: {model_type}")

    return model
