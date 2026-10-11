import json

def load_pruned_model_config(json_path):
    with open(json_path, "r", encoding="utf-8",) as f:
        config = json.load(f)
    # ========================================================
    # 基础检查
     # ========================================================
    if config["model"]["name"] != "ResNet18":
        raise ValueError("当前配置文件不是 ResNet18")
    num_classes = config["model"]["num_classes"]
    after = config["architecture"]["after"]
    # ========================================================
    # 提取每个 BasicBlock 的 hidden_channels
    # ========================================================
    hidden_channels_config = {
        "layer1": [
            after["layer1.0"]["hidden_channels"],
            after["layer1.1"]["hidden_channels"],
        ],
        "layer2": [
            after["layer2.0"]["hidden_channels"],
            after["layer2.1"]["hidden_channels"],
        ],

        "layer3": [
            after["layer3.0"]["hidden_channels"],
            after["layer3.1"]["hidden_channels"],
        ],

        "layer4": [
            after["layer4.0"]["hidden_channels"],
            after["layer4.1"]["hidden_channels"],
        ],
    }

    return (
        config,
        num_classes,
        hidden_channels_config
    )