# GaMO プロジェクト アーキテクチャドキュメント

## 目次
- [1. プロジェクト概要](#1-プロジェクト概要)
- [2. システムアーキテクチャ](#2-システムアーキテクチャ)
- [3. コアモジュール](#3-コアモジュール)
- [4. データフローと処理パイプライン](#4-データフローと処理パイプライン)
- [5. モデルとアルゴリズム](#5-モデルとアルゴリズム)
- [6. データ構造と入出力](#6-データ構造と入出力)
- [7. 環境と依存関係](#7-環境と依存関係)

---

## 1. プロジェクト概要

### プロジェクト名
**GaMO: Geometry-aware Multi-view Diffusion Outpainting for Sparse View 3D Reconstruction**

### 目的
少数のビュー（Sparse View）から高品質な3D再構成を実現するため、幾何学的制約を考慮したマルチビュー拡散モデルによるアウトペインティング技術を提供します。

### 主要技術スタック
- **3D Gaussian Splatting (3DGS)**: リアルタイム3Dシーン表現
- **DUSt3R/MASt3R**: ステレオビジョンベースの3D復元
- **Stable Diffusion**: 画像生成とアウトペインティング
- **COLMAP**: Structure from Motion (SfM)

---

## 2. システムアーキテクチャ

### 2.1 全体構成

```
GaMO_official/
├── 3dgs/              # 初期3DGSトレーニング
├── 3dgs_refine/       # 最終リファインメント3DGS
├── gamo/              # GaMOメインモジュール（拡散アウトペインティング）
├── getmask/           # マスク生成モジュール
├── pointcloud/        # 点群初期化（DUSt3R）
├── env/               # 環境設定ファイル
├── Pipeline.sh        # メインパイプラインスクリプト
├── Point.sh           # 点群生成スクリプト
└── pipeline_common.sh # 共通関数・設定
```

### 2.2 モジュール間の依存関係

```mermaid
graph TD
    A[Input Images] --> B[pointcloud: DUSt3R]
    B --> C[3dgs: Initial Training]
    C --> D[getmask: Mask Generation]
    D --> E[gamo: Outpainting]
    E --> F[3dgs: Alignment]
    F --> G[pointcloud: Refined PCD]
    G --> H[3dgs_refine: Final Training]
    H --> I[Final Rendering]
```

### 2.3 実行環境の分離

プロジェクトは依存関係の競合により**3つのConda環境**を必要とします：

| 環境名 | 用途 | 使用モジュール |
|--------|------|----------------|
| `3dgs` | 3D Gaussian Splatting | 3dgs, 3dgs_refine |
| `GaMO` | 拡散モデル・アライメント | gamo |
| `opamask` | マスク生成・点群初期化 | getmask, pointcloud |

---

## 3. コアモジュール

### 3.1 pointcloud モジュール

**役割**: DUSt3Rを使用した初期点群生成

**主要ファイル**:
- `tools/get_replica_dust3r_pcd.py`: DUSt3Rベースの点群生成エントリーポイント
- `tools/dust3r_to_colmap.py`: DUSt3R形式からCOLMAP形式への変換
- `dust3r/`: DUSt3Rモデルの実装

**入力**:
- `3dgs/data/Input/Duster/{ROOT}/{SCENE}/images/`: 入力画像
- `sparse/0/`: COLMAP形式のカメラパラメータ

**出力**:
- `dust3r_results/{ROOT}/{SCENE}/sparse/0/points3D.ply`: 初期点群

**処理フロー**:
1. COLMAP形式のシーン情報を読み込み
2. DUSt3Rモデルでステレオマッチング
3. 3D点群を生成しPLY形式で保存
4. COLMAP互換フォーマットに変換

---

### 3.2 3dgs モジュール

**役割**: 初期3D Gaussian Splattingトレーニング

**主要ファイル**:
- `train.py` / `train_o.py`: 3DGSトレーニングメインスクリプト
- `scene/gaussian_model.py`: Gaussianモデルの実装
- `gaussian_renderer/__init__.py`: レンダリングエンジン
- `render.py`: レンダリングスクリプト

**キーコンポーネント**:

#### GaussianModel (scene/gaussian_model.py)
```python
class GaussianModel:
    _xyz: torch.Tensor          # 3D位置
    _features_dc: torch.Tensor  # 球面調和関数係数（DC成分）
    _features_rest: torch.Tensor # 球面調和関数係数（高次成分）
    _scaling: torch.Tensor      # スケール
    _rotation: torch.Tensor     # 回転（クォータニオン）
    _opacity: torch.Tensor      # 不透明度
    confidence: torch.Tensor    # 信頼度スコア
```

**データフロー**:
```
Input Images → Camera Scaling (fx/fy × 0.6) → 3DGS Training → Coarse Rendering
```

**出力**:
- `output/Duster/{ROOT}/{SCENE}/{TIMESTAMP}/`: トレーニング済みモデル
- `output/.../coarse/ours_10000/renders/`: 粗いレンダリング結果

---

### 3.3 getmask モジュール

**役割**: 3DGSモデルからマスク画像を生成

**主要ファイル**:
- `render_masks.py`: マスクレンダリングメインスクリプト
- `utils/easy_renderer.py`: 簡易レンダラー
- `filter_floaters.py`: フローター除去処理

**処理**:
1. トレーニング済み3DGSモデルをロード
2. 各ビューポイントからレンダリング
3. アルファチャネルベースでマスク生成
4. マスク画像を保存

**出力**:
- `getmask/output/{POINT}/{ROOT}/{SCENE}/*_mask.png`
- コピー先: `gamo/data/{POINT}/{ROOT}/{SCENE}/masks/`

---

### 3.4 gamo モジュール

**役割**: GaMOメインモジュール - マルチビュー拡散アウトペインティング

**主要ファイル**:
- `run_gamo_mast3r.py`: GaMO実行エントリーポイント
- `train.py`: GaMOモデルトレーニング
- `utils.py`: ユーティリティ関数
- `my_diffusers/`: カスタムDiffusersパイプライン
- `dust3r/`: DUSt3R/MASt3Rモジュール
- `src/modules/`: 位置エンコーディング、スケジューラーなど

**アーキテクチャ**:

#### StableDiffusionMultiViewPipeline
```python
Pipeline Components:
├── UNet2DConditionModel: メイン拡散モデル
├── AutoencoderKL: VAEエンコーダー/デコーダー
├── MASt3R: 3D幾何推定
└── Position Encoding: 3D位置エンコーディング
```

**データフロー**:
```
Input Images + Masks
    ↓
MASt3R (3D Geometry Estimation)
    ↓
Position Encoding (3D → 2D projection)
    ↓
Stable Diffusion (Condition: geometry + mask)
    ↓
Outpainted Images
```

**出力**:
- `gamo/outputs/new/{ROOT}/{SCENE}/images/`: アウトペイント済み画像

---

### 3.5 3dgs_refine モジュール

**役割**: アウトペイント画像を使用した最終リファインメント

**主要ファイル**:
- `train.py`: リファインメントトレーニング
- `render.py`: 最終レンダリング
- `render_depth.py` / `render_depth_2.py`: 深度レンダリング

**3dgsとの違い**:
- **入力画像**: オリジナル + アウトペイント画像（`*_b.png`）
- **トレーニング期間**: より長い（6/9ビュー: 7000イテレーション）
- **損失関数**: 知覚的損失（VGG Loss）を追加可能
- **点群初期化**: DUSt3Rリファインメント点群を使用

**ブレンディング処理**:
```python
# pipeline_common.sh: step_refine_align()
1. アウトペイント画像をリサイズ (INSET_SCALE=0.6)
2. 中央に配置してフェザリングブレンド (FEATHER_FRAC=0.08)
3. オリジナル画像と合成
4. *_b.png として保存
5. cameras.txt / images.txt にメタデータ追加
```

---

## 4. データフローと処理パイプライン

### 4.1 パイプライン全体像

```
Step 0: Initial Pointcloud (opamask env)
    ↓
Step 1: Initial 3DGS Training (3dgs env)
    ↓
Step 1b: Mask Generation (opamask env)
    ↓
Step 2: GaMO Outpainting (GaMO env)
    ↓
Step 3: Alignment & Seed Init (GaMO env)
    ↓
Step 3.5: Pointcloud Refinement (opamask env)
    ↓
Step 4: Final Training (3dgs env)
    ↓
Step 5: Final Rendering (3dgs env)
```

### 4.2 詳細なステップ解説

#### Step 0: Initial DUSt3R Pointcloud
**環境**: `opamask`
**スクリプト**: `Point.sh`
**処理内容**:
```bash
# pointcloud/tools/get_replica_dust3r_pcd.py を実行
INPUT: 3dgs/data/Input/Duster/{ROOT}/{SCENE}/images/
OUTPUT: dust3r_results/{ROOT}/{SCENE}/sparse/0/points3D.ply

# 3dgsディレクトリにコピー
cp dust3r_results/.../points3D.ply → 3dgs/data/Input/Duster/.../sparse/0/
```

**技術詳細**:
- DUSt3Rモデルで複数ビュー間のステレオマッチング
- 信頼度閾値（min_conf）でフィルタリング
- COLMAP互換形式で保存

---

#### Step 1: Initial 3DGS Training
**環境**: `3dgs`
**関数**: `step_initial_3dgs()` (pipeline_common.sh:170)
**処理内容**:

1. **カメラパラメータスケーリング**:
```bash
# sparse/0/ → sparse/coarse/ にコピー
# cameras.txt のfx, fyを0.6倍にスケール
# カメラIDを700+に再割り当て
```

2. **3DGSトレーニング**:
```bash
python train_o.py -s data/Input/Duster/{ROOT}/{SCENE}/ --eval
# イテレーション数: 3ビュー=3000, 6/9ビュー=7000
```

3. **レンダリング**:
```bash
python render.py -s {DATA_PATH} -m {LATEST_TIMESTAMP_DIR}
# coarse/ours_10000/renders/ にレンダリング結果
```

4. **データコピー**:
```bash
# GaMOモジュール用にコピー
images/ → gamo/data/{POINT}/{ROOT}/{SCENE}/images/
renders/ → gamo/data/{POINT}/{ROOT}/{SCENE}/renders/
```

---

#### Step 1b: Mask Generation
**環境**: `opamask`
**関数**: `step_render_masks()` (pipeline_common.sh:222)
**処理内容**:

```bash
python getmask/render_masks.py \
    --source_path 3dgs/data/Input/Duster/{ROOT}/{SCENE} \
    --renderer_base 3dgs/output/Duster/{ROOT} \
    --out_dir getmask/output/... \
    --iteration 10000 \
    --save_rgb

# マスクをGaMOディレクトリにコピー
*_mask.png → gamo/data/{POINT}/{ROOT}/{SCENE}/masks/
```

**マスク生成ロジック**:
- 3DGSレンダリング時のアルファチャネルを使用
- 前景/背景の分離
- アウトペインティング領域の指定に使用

---

#### Step 2: GaMO Outpainting
**環境**: `GaMO`
**関数**: `step_outpaint()` (pipeline_common.sh:252)
**処理内容**:

```bash
cd gamo/
python run_gamo_mast3r.py \
    --input_path data/Duster/{ROOT}/{SCENE}/images \
    --output_path outputs/new/{ROOT}/{SCENE} \
    --nframe 80 \
    --val_cfg 2.0
```

**アルゴリズムフロー**:
```python
# run_gamo_mast3r.py の主要処理
1. 入力画像 + マスク読み込み
2. MASt3R で3D幾何推定
3. Global Position Encoding (3D座標 → 2D特徴マップ)
4. Stable Diffusion Multiview Pipeline:
   - Condition: 幾何情報 + マスク
   - Guidance Scale: 2.0
   - Frames: 80フレーム生成
5. アウトペイント画像保存
```

**パラメータ**:
- `NFRAME`: 生成フレーム数（デフォルト80）
- `VAL_CFG`: Classifier-Free Guidance スケール（デフォルト2.0）

---

#### Step 3: Alignment & Seed Init
**環境**: `GaMO` → `opamask`
**関数**: `step_refine_align()` + `step_seed_pointcloud_from_3dgs()` (pipeline_common.sh:284)

**Part A (GaMO env)**: Alignment
```bash
1. 3dgsデータをコピー
   images/ → 3dgs_refine/data/Input/Duster/{ROOT}/{SCENE}/images/
   images_test/ → 3dgs_refine/.../images_test/
   sparse/ → 3dgs_refine/.../sparse/

2. アウトペイント画像をコピー
   gamo/outputs/new/{ROOT}/{SCENE}/images/*.png
   → 3dgs_refine/.../gamo/*.png

3. ファイル名アライメント（Pythonスクリプト）
   - オリジナル画像とファイル名を一致させる
   - 最初の数字でソート

4. ブレンディング（ENABLE_PASTE_B=1の場合）
   - アウトペイント画像を0.6倍にリサイズ
   - 中央配置 + フェザリングブレンド
   - *_b.png として保存

5. メタデータ更新
   - cameras.txt: 新しいカメラ追加（ID = 元ID × 100, fx/fy × 0.6）
   - images.txt: *_b.png エントリー追加
```

**ブレンディング詳細**:
```python
# Feathered Alpha Blending
INSET_SCALE = 0.6      # アウトペイント画像を60%にリサイズ
FEATHER_FRAC = 0.08    # フェザリング幅（短辺の8%）

alpha = smooth_transition(distance_from_edge, feather_width)
result = alpha * outpaint + (1 - alpha) * original
```

**Part B (GaMO env)**: Seed Pointcloud
```bash
# 初期3DGSの点群をコピー
3dgs/data/.../sparse/0/points3D.ply
→ 3dgs_refine/data/.../sparse/0/points3D.ply
```

---

#### Step 3.5: Pointcloud Refinement
**環境**: `opamask`
**関数**: `step_pointcloud_init()` (pipeline_common.sh:664)

```bash
python pointcloud/tools/get_replica_dust3r_pcd.py \
    --root 3dgs_refine/data/Input/Duster/{ROOT} \
    --scenes {SCENE} \
    --dataset {ROOT} \
    --n_views 6 \
    --min_conf 1 \
    --out_root dust3r_results

# リファインメント点群をコピー
dust3r_results/{ROOT}/{SCENE}/sparse/0/points3D.ply
→ 3dgs_refine/data/.../sparse/0/points3D.ply (上書き)
```

**目的**:
- アウトペイント画像を含めた全ビューで点群を再生成
- より密で正確な初期化

---

#### Step 4: Final Training
**環境**: `3dgs`
**関数**: `step_refine_train()` (pipeline_common.sh:699)

```bash
cd 3dgs_refine/
python train.py \
    -s data/Input/Duster/{ROOT}/{SCENE} \
    --eval \
    --total_iteration {TOTAL_ITER}

# イテレーション数の決定
3ビュー: 3000
6/9ビュー: 7000

# 出力を集約
3dgs_refine/output/... → output/Duster/{ROOT}/{SCENE}/{TIMESTAMP}/
```

**トレーニング詳細**:
- オリジナル画像 + *_b.png（ブレンド済みアウトペイント）
- リファインメント点群から初期化
- 損失関数: L1 + SSIM + LPIPS (optional) + VGG Loss (optional)

---

#### Step 5: Final Rendering
**環境**: `3dgs`
**関数**: `step_refine_render()` (pipeline_common.sh:734)

```bash
python 3dgs_refine/render.py \
    --model_path output/Duster/{ROOT}/{SCENE}/{LATEST_TIMESTAMP} \
    --iteration -1 \
    --total_iteration {TOTAL_ITER}

# 出力: test/, train/ ビューのレンダリング結果
```

---

### 4.3 データフロー図

```
[Input Images (6 views)]
        ↓
[DUSt3R] → points3D.ply
        ↓
[3DGS Training (coarse)] → gaussian model (10k iter)
        ↓
[Render Masks] → *_mask.png
        ↓                ↓
[Input Images] + [Masks] → [GaMO Outpainting]
                                ↓
                        [Outpainted Images (80 frames)]
                                ↓
                    [Alignment & Blending] → *_b.png
                                ↓
                    [DUSt3R Refinement] → refined_points3D.ply
                                ↓
                [3DGS Refine Training (7k iter)]
                                ↓
                        [Final Rendering]
```

---

## 5. モデルとアルゴリズム

### 5.1 3D Gaussian Splatting

**原理**:
各3Dポイントを3Dガウス分布として表現し、高速な微分可能レンダリングを実現。

**パラメータ**:
- **位置** (xyz): 3Dガウスの中心座標
- **共分散**: スケール(scaling) + 回転(rotation)から計算
- **色**: 球面調和関数（Spherical Harmonics）係数
- **不透明度**: α値

**レンダリング方程式**:
```
C = Σ c_i α_i Π(1 - α_j)  (j < i)
where c_i = SH(view_direction)
      α_i = opacity × exp(-0.5 * Σ^-1)
```

**最適化**:
- Adaptive Density Control: 勾配に基づいてガウスを分割/統合
- 損失関数: L1 + D-SSIM (+ LPIPS + VGG)

---

### 5.2 DUSt3R (Depth from Uncalibrated Stereo Transformer)

**目的**: キャリブレーション不要なステレオビジョン

**アーキテクチャ**:
```
Input Image Pair
    ↓
[ViT Encoder] → Image Features
    ↓
[Transformer Decoder] → Per-pixel:
                        - Depth
                        - Confidence
                        - 3D Point
    ↓
[Global Alignment] → Aligned Point Cloud
```

**出力**:
- 各ピクセルの3D座標
- 信頼度マップ
- カメラポーズ推定

---

### 5.3 MASt3R (Matching and Stereo 3D Reconstruction)

**DUSt3Rの拡張版**:
- より正確な特徴マッチング
- メトリックスケール推定
- SLAM統合機能

**GaMOでの使用**:
```python
# gamo/run_gamo_mast3r.py
model = AsymmetricMASt3R.from_pretrained(model_path)
output = inference(pairs, model, device)
scene = global_aligner(output, mode=GlobalAlignerMode.ModularPointCloudOptimizer)
```

---

### 5.4 Stable Diffusion Multi-View Pipeline

**カスタムパイプライン**: `my_diffusers/pipelines/stable_diffusion/`

**コンディショニング**:
1. **幾何条件**: MASt3Rからの3D位置エンコーディング
2. **マスク条件**: インペイント領域の指定
3. **マルチビュー一貫性**: クロスビュー注意機構

**処理フロー**:
```python
# UNet2DConditionModel
encoder_hidden_states = [
    position_encoding_3d(pts3d, camera_params),  # 幾何情報
    text_embedding,                               # テキスト条件
]
latent = unet(latent, timestep, encoder_hidden_states)
```

---

## 6. データ構造と入出力

### 6.1 ディレクトリ構造

```
3dgs/data/Input/Duster/{ROOT}/{SCENE}/
├── images/                  # 入力画像 (6 views)
│   ├── frame_00000.png
│   ├── frame_00001.png
│   └── ...
├── images_test/             # テスト画像
├── sparse/
│   ├── 0/                   # オリジナルCOLMAP
│   │   ├── cameras.txt
│   │   ├── images.txt
│   │   └── points3D.ply
│   ├── coarse/              # スケール済み (fx/fy × 0.6)
│   │   ├── cameras.txt
│   │   └── images.txt
│   └── test/                # テストビュー用
└── ...
```

### 6.2 COLMAP フォーマット

#### cameras.txt
```
# CAMERA_ID MODEL WIDTH HEIGHT PARAMS
1 PINHOLE 640 480 fx fy cx cy
```

サポートモデル:
- PINHOLE: fx, fy, cx, cy
- SIMPLE_PINHOLE: f, cx, cy
- RADIAL: f, cx, cy, k1, k2
- OPENCV: fx, fy, cx, cy, k1, k2, p1, p2

#### images.txt
```
# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
1 0.999 0.001 0.002 0.003 0.5 0.3 1.2 1 frame_00000.png
# POINTS2D[] as (X, Y, POINT3D_ID)
```

#### points3D.ply
PLY形式の3D点群:
```
element vertex N
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
```

---

### 6.3 3DGS モデルファイル

**保存先**: `output/Duster/{ROOT}/{SCENE}/{TIMESTAMP}/`

**ファイル構成**:
```
point_cloud/
├── iteration_3000/
│   └── point_cloud.ply      # 保存されたガウスパラメータ
└── iteration_7000/
    └── point_cloud.ply

{coarse,test,train}/
└── ours_{iteration}/
    ├── renders/             # レンダリング画像
    ├── gt/                  # Ground Truth
    └── vis_depth/           # 深度可視化

cameras.json                 # カメラパラメータ
cfg_args                     # トレーニング設定
```

**point_cloud.ply 構造**:
```python
vertex properties:
- x, y, z          # 位置
- nx, ny, nz       # 法線（未使用）
- f_dc_0..2        # SH DC成分
- f_rest_0..44     # SH高次成分 (最大degree 3)
- opacity          # 不透明度
- scale_0..2       # スケール
- rot_0..3         # 回転（クォータニオン）
```

---

### 6.4 GaMO 出力フォーマット

```
gamo/outputs/new/{ROOT}/{SCENE}/
├── images/
│   ├── 0000.png             # アウトペイント画像
│   ├── 0001.png
│   └── ...
├── depth_vis/               # 深度可視化（オプション）
└── trajectory/              # カメラ軌跡（オプション）
```

---

## 7. 環境と依存関係

### 7.1 Conda環境

#### env_3dgs.yml
```yaml
name: 3dgs
dependencies:
  - python=3.9
  - pytorch
  - torchvision
  - cuda-toolkit
  - pip:
    - diff-gaussian-rasterization
    - simple-knn
    - plyfile
    - lpips
```

主要用途: 3DGSトレーニング・レンダリング

---

#### env_GaMO.yml
```yaml
name: GaMO
dependencies:
  - python=3.10
  - pytorch
  - diffusers
  - transformers
  - pip:
    - mast3r
    - dust3r
    - omegaconf
```

主要用途: 拡散モデルアウトペインティング

---

#### env_opamask.yml
```yaml
name: opamask
dependencies:
  - python=3.9
  - pytorch
  - opencv
  - pip:
    - dust3r
    - plyfile
```

主要用途: マスク生成、点群初期化

---

### 7.2 Gitサブモジュール

```
3dgs/submodules/
├── diff-gaussian-rasterization-confidence/  # 3DGSレンダラー
└── simple-knn/                               # K近傍探索

gamo/submodules/
└── MASt3R-SLAM/                              # MASt3Rモジュール
    └── thirdparty/
        ├── mast3r/                           # MASt3Rモデル
        └── in3d/                             # 3D処理ユーティリティ
```

---

### 7.3 外部モデルウェイト

**必須ダウンロード**:
```
gamo/check_points/
├── pretrained_model/           # GaMO学習済みモデル
│   └── (Stable Diffusion ベース)
└── DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
```

**オプション**:
```
gamo/check_points/
└── stable-diffusion-2-1-base/  # Stable Diffusion 2.1

gamo/submodules/MASt3R-SLAM/thirdparty/mast3r/weights/
└── MASt3R_ViTLarge_*.pth
```

---

### 7.4 主要Python依存ライブラリ

| ライブラリ | バージョン | 用途 |
|-----------|-----------|------|
| torch | 2.0+ | ディープラーニングフレームワーク |
| diffusers | 0.21+ | 拡散モデルパイプライン |
| transformers | 4.30+ | ViTエンコーダー |
| opencv-python | 4.8+ | 画像処理 |
| plyfile | 0.8+ | PLY形式読み書き |
| trimesh | 3.21+ | メッシュ処理 |
| lpips | 0.1.4 | 知覚的類似度 |
| omegaconf | 2.3+ | 設定管理 |

---

## 8. パフォーマンスとスケーリング

### 8.1 メモリ要件

| ステップ | GPU VRAM | 処理時間（目安） |
|---------|----------|----------------|
| Step 0: DUSt3R | 12GB | 5-10分 |
| Step 1: 初期3DGS | 8GB | 10-20分 |
| Step 2: GaMO Outpaint | 24GB | 30-60分 |
| Step 4: リファイン3DGS | 12GB | 20-40分 |

### 8.2 スケーラビリティ

**入力ビュー数による変動**:
- 3ビュー: 高速だが品質低
- 6ビュー: **推奨設定** (品質とスピードのバランス)
- 9ビュー: 最高品質だが処理時間増

**生成フレーム数**:
- `NFRAME=80`: デフォルト（約80ビュー生成）
- より多く生成すると品質向上だが時間増加

---

## 9. トラブルシューティング

### 9.1 環境チェック機能

各ステップ実行前に環境検証:
```bash
# Pipeline.sh
check_env() {
    if [[ "${CONDA_DEFAULT_ENV}" != "$expected" ]]; then
        echo "❌ Environment Mismatch!"
        exit 1
    fi
}
```

### 9.2 よくある問題

**問題1**: `FileNotFoundError: images_test`
- **原因**: Step 3でimages_testがコピーされていない
- **解決**: pipeline_common.sh:311でrsync追加済み

**問題2**: DUSt3R OOM
- **原因**: GPU VRAM不足
- **解決**: `--min_conf`を上げてポイント数削減

**問題3**: ブレンディング不自然
- **原因**: INSET_SCALE / FEATHER_FRACが不適切
- **解決**: 環境変数で調整
```bash
export INSET_SCALE=0.7
export FEATHER_FRAC=0.1
```

---

## 10. 今後の改善予定

プロジェクトTODOより:
- ✅ マルチステージコードリリース
- ✅ サンプルデータセット提供
- ⬜ 3つの環境を1つに統合
- ⬜ ワンクリック実行スクリプト
- ⬜ 追加評価データセット

---

## 11. 参照

- [プロジェクトページ](https://yichuanh.github.io/GaMO/)
- [ArXiv論文](https://arxiv.org/abs/2512.25073)
- [3D Gaussian Splatting論文](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
- [DUSt3R GitHub](https://github.com/naver/dust3r)
- [MASt3R GitHub](https://github.com/naver/mast3r)

---

**ドキュメント作成日**: 2026-01-04
**バージョン**: v1.0
**GaMOプロジェクトバージョン**: v1 (公式リリース)
