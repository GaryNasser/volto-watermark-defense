"""论文原始数值（作为实验结果的对照基准）。

数值来自论文 PDF 的表格截图（Table II–VIII），逐格誊写/OCR 后人工校正。
`report*.py` 里的对照常量都从这里取，避免两处维护。
"""

# ---------------------------------------------------------------- Table II
# 「EXPERIMENTAL RESULTS OF TRAINING SR MODELS ON THREE DATASETS」
# 结构：dataset -> method -> (PESQ, SNR, {model: (EER, ACC)})
TABLE_II = {
    "Vox": {
        "Clean": (None, None, {
            "tdnn": (21.95, 75.46), "ecapa": (18.75, 83.71), "resnetse": (15.94, 89.17),
            "res2net": (27.06, 57.62), "eres2net": (15.07, 86.49), "cam++": (20.42, 75.97)}),
        "CUDA": (2.60, -1.70, {
            "tdnn": (26.96, 73.09), "ecapa": (21.27, 78.14), "resnetse": (21.88, 78.96),
            "res2net": (32.66, 53.40), "eres2net": (20.21, 82.26), "cam++": (28.51, 64.84)}),
        "SN": (1.52, 10.76, {
            "tdnn": (24.65, 74.63), "ecapa": (23.10, 79.58), "resnetse": (22.35, 76.59),
            "res2net": (32.63, 49.48), "eres2net": (21.73, 73.50), "cam++": (23.62, 66.70)}),
        "EMN": (1.42, 4.74, {
            "tdnn": (28.33, 64.02), "ecapa": (25.73, 78.45), "resnetse": (24.89, 76.18),
            "res2net": (36.88, 48.76), "eres2net": (25.79, 64.93), "cam++": (25.18, 66.70)}),
        "RUE": (1.23, 13.71, {
            "tdnn": (27.56, 67.52), "ecapa": (24.30, 73.81), "resnetse": (25.87, 77.83),
            "res2net": (34.13, 49.38), "eres2net": (25.11, 73.91), "cam++": (28.45, 68.55)}),
        "TUE": (1.61, 4.00, {
            "tdnn": (32.45, 63.91), "ecapa": (30.25, 69.38), "resnetse": (26.76, 70.82),
            "res2net": (36.09, 48.76), "eres2net": (32.42, 64.84), "cam++": (32.68, 57.73)}),
        "WaveFuzz": (1.78, 10.28, {
            "tdnn": (21.83, 78.96), "ecapa": (21.39, 81.34), "resnetse": (19.55, 78.65),
            "res2net": (28.47, 58.45), "eres2net": (18.39, 75.87), "cam++": (22.97, 73.42)}),
        "Volto+": (2.13, 7.96, {
            "tdnn": (26.57, 65.24), "ecapa": (29.68, 82.47), "resnetse": (22.88, 76.39),
            "res2net": (40.23, 44.94), "eres2net": (22.13, 67.62), "cam++": (24.77, 64.26)}),
        "Volto*": (2.09, 9.01, {
            "tdnn": (26.29, 70.25), "ecapa": (24.11, 80.10), "resnetse": (22.44, 66.49),
            "res2net": (28.89, 49.79), "eres2net": (21.97, 72.88), "cam++": (25.55, 70.75)}),
    },
    "CMU": {
        "Clean": (None, None, {
            "tdnn": (26.74, 69.89), "ecapa": (25.58, 72.26), "resnetse": (24.93, 73.09),
            "res2net": (33.86, 48.96), "eres2net": (26.43, 67.31), "cam++": (26.21, 64.43)}),
        "CUDA": (2.35, 1.25, {
            "tdnn": (31.50, 59.58), "ecapa": (30.09, 58.35), "resnetse": (24.89, 69.17),
            "res2net": (30.96, 49.58), "eres2net": (24.25, 64.63), "cam++": (31.05, 50.82)}),
        "SN": (1.81, 18.76, {
            "tdnn": (28.46, 65.56), "ecapa": (28.56, 68.35), "resnetse": (27.85, 72.98),
            "res2net": (30.05, 53.40), "eres2net": (28.03, 70.51), "cam++": (28.46, 58.24)}),
        "EMN": (1.33, 12.30, {
            "tdnn": (32.13, 59.58), "ecapa": (28.75, 62.16), "resnetse": (24.15, 72.47),
            "res2net": (30.07, 49.79), "eres2net": (23.45, 67.93), "cam++": (27.27, 60.92)}),
        "RUE": (1.78, 22.13, {
            "tdnn": (28.73, 61.64), "ecapa": (24.25, 72.78), "resnetse": (22.66, 77.93),
            "res2net": (30.55, 51.34), "eres2net": (23.72, 71.03), "cam++": (26.60, 65.15)}),
        "TUE": (1.23, 12.00, {
            "tdnn": (29.52, 59.89), "ecapa": (28.98, 62.26), "resnetse": (26.72, 70.10),
            "res2net": (31.31, 51.03), "eres2net": (23.18, 70.92), "cam++": (29.50, 59.07)}),
        "WaveFuzz": (1.53, 10.26, {
            "tdnn": (25.65, 67.73), "ecapa": (23.44, 74.12), "resnetse": (23.78, 67.11),
            "res2net": (32.96, 46.39), "eres2net": (26.11, 64.02), "cam++": (26.43, 62.26)}),
        "Volto+": (2.28, 15.67, {
            "tdnn": (27.65, 64.04), "ecapa": (26.87, 71.84), "resnetse": (25.13, 68.65),
            "res2net": (34.65, 44.27), "eres2net": (26.03, 59.69), "cam++": (27.14, 60.68)}),
        "Volto*": (2.24, 16.60, {
            "tdnn": (28.51, 64.16), "ecapa": (25.69, 72.97), "resnetse": (25.85, 65.97),
            "res2net": (32.96, 46.39), "eres2net": (25.25, 64.84), "cam++": (29.69, 60.94)}),
    },
    "FSC": {
        "Clean": (None, None, {
            "tdnn": (28.74, 69.07), "ecapa": (29.10, 67.47), "resnetse": (25.61, 68.40),
            "res2net": (31.21, 56.93), "eres2net": (26.02, 69.89), "cam++": (27.61, 62.16)}),
        "CUDA": (2.65, 1.16, {
            "tdnn": (34.01, 50.41), "ecapa": (32.59, 54.32), "resnetse": (28.99, 60.51),
            "res2net": (37.99, 38.45), "eres2net": (35.52, 54.63), "cam++": (33.32, 56.39)}),
        "SN": (1.38, 16.08, {
            "tdnn": (32.68, 65.25), "ecapa": (29.68, 70.72), "resnetse": (30.39, 67.93),
            "res2net": (30.65, 48.24), "eres2net": (31.33, 58.24), "cam++": (31.05, 60.92)}),
        "EMN": (1.16, 10.83, {
            "tdnn": (34.37, 61.95), "ecapa": (30.72, 66.08), "resnetse": (29.80, 66.59),
            "res2net": (31.96, 53.19), "eres2net": (27.89, 63.81), "cam++": (29.61, 56.18)}),
        "RUE": (1.34, 19.26, {
            "tdnn": (32.24, 66.59), "ecapa": (28.74, 70.30), "resnetse": (27.62, 71.75),
            "res2net": (33.20, 53.91), "eres2net": (27.98, 64.43), "cam++": (33.70, 57.93)}),
        "TUE": (1.14, 10.17, {
            "tdnn": (33.83, 62.78), "ecapa": (31.65, 68.55), "resnetse": (30.21, 71.64),
            "res2net": (33.48, 51.13), "eres2net": (26.54, 67.21), "cam++": (28.60, 58.55)}),
        "WaveFuzz": (1.82, 7.22, {
            "tdnn": (28.93, 61.13), "ecapa": (29.75, 63.19), "resnetse": (27.41, 66.59),
            "res2net": (34.69, 44.84), "eres2net": (28.85, 54.32), "cam++": (29.55, 58.96)}),
        "Volto+": (2.40, 12.41, {
            "tdnn": (31.36, 55.87), "ecapa": (29.47, 60.92), "resnetse": (30.43, 56.70),
            "res2net": (37.07, 38.65), "eres2net": (31.32, 48.45), "cam++": (30.94, 55.05)}),
        "Volto*": (2.37, 13.36, {
            "tdnn": (31.55, 62.26), "ecapa": (29.75, 66.59), "resnetse": (26.87, 66.18),
            "res2net": (32.78, 47.93), "eres2net": (28.85, 54.32), "cam++": (29.55, 58.96)}),
    },
}

# ---------------------------------------------------------------- Table III
# 「WATERMARKING VERIFICATION ACCURACY」：(CA, BGM, WM)
TABLE_III = {
    "Vox": {
        "tdnn": {
            "clean": (0.77, 3.47, 3.43),
            "volto_plus": (2.68, 9.20, 26.76),
            "volto_star": (1.55, 7.00, 15.24)},
        "ecapa": {
            "clean": (2.05, 2.05, 4.67),
            "volto_plus": (4.03, 7.00, 16.76),
            "volto_star": (3.04, 7.43, 14.59)},
        "resnetse": {
            "clean": (2.09, 5.09, 5.14),
            "volto_plus": (3.60, 10.54, 12.78),
            "volto_star": (4.74, 10.82, 19.09)},
        "res2net": {
            "clean": (1.83, 4.16, 3.69),
            "volto_plus": (3.32, 10.75, 17.40),
            "volto_star": (4.95, 11.46, 23.48)},
        "eres2net": {
            "clean": (2.11, 2.47, 4.67),
            "volto_plus": (4.38, 6.51, 16.76),
            "volto_star": (3.71, 5.73, 14.59)},
        "cam++": {
            "clean": (2.17, 4.95, 5.11),
            "volto_plus": (3.68, 8.42, 24.77),
            "volto_star": (2.90, 7.99, 21.04)},
    },
}

# ---------------------------------------------------------------- Table IV
# 「EXPERIMENTAL RESULTS ON AVERAGE GENERATION TIME」：(iteration_s, generation_s)
TABLE_IV = {
    "CUDA": {"Vox": (0, 0.01), "CMU": (0, 0.01), "FSC": (0, 0.01)},
    "SN": {"Vox": (0, 0.01), "CMU": (0, 0.01), "FSC": (0, 0.01)},
    "EMN": {"Vox": (5.86e3, 0.01), "CMU": (5.94e3, 0.01), "FSC": (2.87e4, 0.01)},
    "RUE": {"Vox": (2.79e4, 0.01), "CMU": (3.77e4, 0.01), "FSC": (4.54e4, 0.01)},
    "TUE": {"Vox": (1.01e5, 0.01), "CMU": (1.36e5, 0.01), "FSC": (3.01e5, 0.01)},
    "Volto+": {"Vox": (0, 17.12), "CMU": (0, 9.08), "FSC": (0, 8.33)},
    "Volto*": {"Vox": (0, 18.61), "CMU": (0, 10.73), "FSC": (0, 9.80)},
}

# ---------------------------------------------------------------- Table V
# 「PERCEPTUAL QUALITY EVALUATION USING WV-MOS AND UT-MOS PREDICTORS」
# 论文 Table V 没给 Clean 行（OCR 无法稳定读出），这里只收基线/Volto 行。
TABLE_V = {
    "Vox": {
        "CUDA": (2.87, 2.07), "SN": (1.38, 1.19), "EMN": (-0.003, 1.43),
        "RUE": (1.28, 1.47), "TUE": (1.24, 1.32),
        "Volto+": (2.52, 2.30), "Volto*": (2.56, 2.00),
    },
    "CMU": {
        "CUDA": (3.99, 3.01), "SN": (3.79, 3.40), "EMN": (2.80, 2.06),
        "RUE": (3.70, 2.84), "TUE": (2.47, 1.66),
        "Volto+": (3.83, 3.65), "Volto*": (3.84, 3.38),
    },
    "FSC": {
        "CUDA": (3.44, 2.39), "SN": (5.18, 3.53), "EMN": (1.21, 1.76),
        "RUE": (2.40, 2.07), "TUE": (1.13, 1.49),
        "Volto+": (2.66, 2.81), "Volto*": (2.65, 2.39),
    },
}

# --------------------------------------------------------------- Table VI
# 「ACCURACY RESULTS ON PRE-TRAINED SR MODELS」：(ResNetSE, ERes2Net, CAM++)
TABLE_VI = {
    "CMU": {
        "Clean": (95.29, 95.94, 85.60), "CUDA": (0.789, 0.256, 3.117),
        "SN": (72.45, 66.95, 50.38), "EMN": (71.21, 70.12, 46.73),
        "RUE": (80.46, 81.14, 55.37), "TUE": (65.53, 63.41, 41.89),
        "Volto+": (1.832, 2.475, 2.170), "Volto*": (0.959, 1.777, 1.788),
    },
    "FSC": {
        "Clean": (93.44, 93.36, 78.05), "CUDA": (64.67, 65.48, 32.18),
        "SN": (25.68, 27.55, 16.49), "EMN": (37.12, 37.37, 18.14),
        "RUE": (47.29, 42.67, 18.55), "TUE": (35.83, 30.30, 15.15),
        "Volto+": (30.15, 23.58, 17.31), "Volto*": (34.24, 20.97, 19.67),
    },
}

# -------------------------------------------------------------- Table VII
# 「EXPERIMENTAL RESULTS ON THE VOX DATASET AGAINST COMPRESSION」
# 列：None / down 8k,10k,12k / mp3 64,128,192 / quant 8,9,10；(EER, ACC)
TABLE_VII = {
    "Clean": {
        "none": (15.07, 86.49),
        "downsample8000": (21.26, 76.90), "downsample10000": (17.87, 82.61),
        "downsample12000": (18.17, 82.78),
        "mp3_64": (15.92, 85.56), "mp3_128": (16.90, 81.23), "mp3_192": (15.97, 83.09),
        "quantize8": (16.30, 82.47), "quantize9": (16.21, 83.81),
        "quantize10": (15.42, 82.98),
    },
    "Volto+": {
        "none": (22.13, 67.62),
        "downsample8000": (22.01, 63.91), "downsample10000": (22.72, 69.07),
        "downsample12000": (22.35, 67.11),
        "mp3_64": (20.86, 68.24), "mp3_128": (20.49, 68.45), "mp3_192": (20.61, 69.89),
        "quantize8": (19.76, 75.77), "quantize9": (20.81, 72.78),
        "quantize10": (21.20, 70.92),
    },
    "Volto*": {
        "none": (21.97, 72.88),
        "downsample8000": (26.60, 61.64), "downsample10000": (24.96, 74.02),
        "downsample12000": (23.16, 74.63),
        "mp3_64": (22.15, 72.87), "mp3_128": (21.76, 72.57), "mp3_192": (21.59, 74.63),
        "quantize8": (21.53, 72.78), "quantize9": (22.03, 74.74),
        "quantize10": (20.90, 74.84),
    },
}

# --------------------------------------------------------------- Table VIII
# 「EXPERIMENTAL RESULTS ON DIFFERENT RATES OF UNLEARNABLE DATA」
# structure: method -> {ratio: (EER%, ACC%)}
TABLE_VIII = {
    "Volto+": {
        0.0: (15.07, 86.49), 0.1: (15.49, 82.16), 0.2: (15.17, 85.05),
        0.3: (15.28, 83.71), 0.4: (16.00, 81.85), 0.5: (14.50, 82.37),
        0.6: (15.39, 83.09), 0.7: (16.04, 80.92), 0.8: (16.26, 79.48),
        0.9: (19.32, 76.18), 1.0: (22.13, 67.62),
    },
    "Volto*": {
        0.0: (15.07, 86.49), 0.1: (15.14, 81.85), 0.2: (16.54, 83.19),
        0.3: (16.25, 84.63), 0.4: (15.35, 84.22), 0.5: (15.28, 82.37),
        0.6: (16.49, 82.16), 0.7: (16.95, 82.26), 0.8: (17.80, 80.72),
        0.9: (18.59, 79.48), 1.0: (21.97, 72.88),
    },
}

# 正文里出现的关键结论数字
PAPER_HEADLINE = {
    "acc_max_drop_pp": 21.44,      # "Volto achieves a maximum reduction of 21.44% in model accuracy"
    "eer_avg_rise_pp": 13.17,      # "an increase of 13.17% in average EER"
    "volto_vox_acc_drop_pp": 8.31, # "Volto successfully reduces model accuracy by 8.31%"
    "ablation_eer_tdnn_pp": 4.03,  # 单阶段 vs 完整：EER 差
    "ablation_acc_tdnn_pp": 9.96,
    "ablation_eer_ecapa_pp": 3.75,
    "ablation_acc_ecapa_pp": 4.95,
    "wm_snr_vox_db": 7.91,
    "wm_snr_cmu_db": 15.60,
    "wm_snr_fsc_db": 12.29,
}


def table2_vox(method, model):
    """论文 Table II 的 Vox 列：(EER, ACC)，没有则 None。"""
    entry = TABLE_II["Vox"].get(method)
    if not entry:
        return None
    return entry[2].get(model)


def table2_vox_quality(method):
    """论文 Table II 的 Vox 列音质：(PESQ, SNR)。"""
    entry = TABLE_II["Vox"].get(method)
    if not entry:
        return None
    return entry[0], entry[1]


def table3_vox(model, train):
    """论文 Table III 的 Vox 行：(CA, BGM, WM)。"""
    return TABLE_III["Vox"].get(model, {}).get(train)


def table4_vox(method):
    """论文 Table IV 的 Vox 行：(iteration_s, generation_s)。"""
    return TABLE_IV.get(method, {}).get("Vox")


def table8_vox(method, ratio):
    """论文 Table VIII 的某方法在某保护比例下的 (EER, ACC)。"""
    row = TABLE_VIII.get(method, {})
    for r, v in row.items():
        if abs(r - ratio) < 1e-6:
            return v
    return None
