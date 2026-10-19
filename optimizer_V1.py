from torch import optim as optim


def build_optimizer(config, model):
    """
    Build optimizer with different learning rates for different modules.
    Also set weight decay of normalization / bias to 0 by default.
    """

    skip = {}
    skip_keywords = {}

    if hasattr(model, "no_weight_decay"):
        skip = model.no_weight_decay()

    if hasattr(model, "no_weight_decay_keywords"):
        skip_keywords = model.no_weight_decay_keywords()

    # 修改点：这里把 config 传进去，因为不同模块的 lr 需要从 config.TRAIN.BASE_LR 得到
    parameters = set_weight_decay(model, skip, skip_keywords, config)

    opt_lower = config.TRAIN.OPTIMIZER.NAME.lower()

    if opt_lower == "sgd":
        optimizer = optim.SGD(
            parameters,
            momentum=config.TRAIN.OPTIMIZER.MOMENTUM,
            nesterov=True,
            lr=config.TRAIN.BASE_LR,
            weight_decay=config.TRAIN.WEIGHT_DECAY,
        )

    elif opt_lower == "adamw":
        optimizer = optim.AdamW(
            parameters,
            eps=config.TRAIN.OPTIMIZER.EPS,
            betas=config.TRAIN.OPTIMIZER.BETAS,
            lr=config.TRAIN.BASE_LR,
            weight_decay=config.TRAIN.WEIGHT_DECAY,
        )

    else:
        raise ValueError(f"Unsupported optimizer: {config.TRAIN.OPTIMIZER.NAME}")

    return optimizer


def set_weight_decay(model, skip_list=(), skip_keywords=(), config=None):
    """
    Set different learning rates for different modules,
    while keeping no weight decay for norm / bias / specified parameters.
    """

    base_lr = config.TRAIN.BASE_LR
    weight_decay = config.TRAIN.WEIGHT_DECAY

    # ==========================================================
    # 这里根据你的模型结构设置不同模块的学习率
    # 左边是参数名中包含的关键词，右边是对应学习率
    # 更具体的模块名要写在前面，避免被更宽泛的关键词提前匹配
    # ==========================================================
    lr_rules = [
        # 共享专家：如果是预训练过的，建议学习率小一些
        ("MOE_V1.shared_seg_experts", base_lr * 0.3),
        ("MOE_V1.shared_cls_experts", base_lr * 0.3),

        # router 和 routed experts：正常学习率
        # ("MOE_V2.router", base_lr),
        # ("MOE_V2.experts", base_lr),

        # backbone / Swin 主干：建议小学习率，防止破坏预训练特征
        # ("backbone_stages", base_lr * 0.1),
        # ("patch_embed", base_lr * 0.1),
        # ("layers", base_lr * 0.1),

        # 最后的回归头 / 分类头：通常是新初始化，可以大学习率
        # ("fc", base_lr * 2.0),
    ]

    parameter_groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # 获取当前参数对应的学习率
        lr = get_lr_by_name(name, lr_rules, base_lr)

        # 判断当前参数是否需要 weight decay
        if (
            len(param.shape) == 1
            or name.endswith(".bias")
            or (name in skip_list)
            or check_keywords_in_name(name, skip_keywords)
        ):
            this_weight_decay = 0.0
        else:
            this_weight_decay = weight_decay

        # 用 lr 和 weight_decay 共同作为 group key
        group_name = f"lr_{lr}_wd_{this_weight_decay}"

        if group_name not in parameter_groups:
            parameter_groups[group_name] = {
                "params": [],
                "lr": lr,
                "weight_decay": this_weight_decay,
            }

        parameter_groups[group_name]["params"].append(param)

    return list(parameter_groups.values())


def get_lr_by_name(name, lr_rules, base_lr):
    """
    Match parameter name with lr rules.
    If no rule matches, use base_lr.
    """

    for keyword, lr in lr_rules:
        if keyword in name:
            return lr

    return base_lr


def check_keywords_in_name(name, keywords=()):
    isin = False
    for keyword in keywords:
        if keyword in name:
            isin = True
    return isin