# LeakPro

![Tests](https://github.com/aidotse/LeakPro/actions/workflows/run_tests.yml/badge.svg)
![Last Commit](https://img.shields.io/github/last-commit/aidotse/LeakPro)
![License](https://img.shields.io/github/license/aidotse/LeakPro)
![Open Issues](https://img.shields.io/github/issues/aidotse/LeakPro)
![Open PRs](https://img.shields.io/github/issues-pr/aidotse/LeakPro)
![Downloads](https://img.shields.io/github/downloads/aidotse/LeakPro/total)
![Coverage](https://github.com/aidotse/LeakPro/blob/gh-pages/coverage.svg)

## About the project
<img align="left" width="250" height="250" src="https://github.com/aidotse/LeakPro/blob/main/resources/logo.jpg">


LeakPro was created to enable seamless risk assessment of leaking sensitive data when sharing machine learning models or synthetic datasets.  
To achieve this, it consolidates state-of-the-art privacy attacks into a unified and user-friendly tool, designed with a focus on realistic threat models and practical applicability.

When running LeakPro, results are automatically collected, summarized, and presented in a comprehensive PDF report. This report is designed for easy sharing with stakeholders and to provide a solid foundation for risk assessment, compliance documentation, and decision-making around data sharing and model deployment.

The recent [opinion from the EDPB](https://www.edpb.europa.eu/system/files/2024-12/edpb_opinion_202428_ai-models_en.pdf) has further underscored the necessity of a tool like LeakPro, emphasizing that to argue about model anonymity, a released model must have undergone stress-testing with “all means reasonably likely to be used” by an adversary.



## Philosophy behind LeakPro


LeakPro is built on the idea that privacy risks in machine learning can be framed as an [adversarial game](https://arxiv.org/abs/2212.10986) between a challenger and an attacker. In this framework, the attacker attempts to infer sensitive information from the challenger, while the challenger controls what information is exposed. By adjusting these controls, LeakPro allows users to explore different threat models, simulating various real-world attack scenarios.  

One common concern is that future attacks may surpass those currently known. To address this, LeakPro adopts a proactive approach, equipping adversaries with more side information than they would typically have in reality. This ensures that LeakPro does not just evaluate existing risks but also anticipates and tests against stronger, future threats, all while keeping assumptions realistic and relevant to practical scenarios. By integrating these principles, LeakPro serves as a flexible and robust tool for assessing privacy risks in machine learning models, helping researchers and practitioners stress-test their systems before real-world vulnerabilities emerge.  

LeakPro is designed to minimize user burden, requiring minimal manual input and featuring automated hyperparameter tuning for relevant attacks. The development is organized into four parallel legs with a shared architectural backbone:  
- **Membership Inference Attacks (MIA):**  
  This WP focuses on attacks that determine whether a specific data point was used in training. Adversaries in this setting have black-box access to the model, motivated by findings in the literature that black-box attacks can be as effective as white-box attacks.  

- **Model Inversion Attacks (MInvA):**  
  This recently initiated WP explores attacks that aim to reconstruct sensitive training data. In this case, the adversary is assumed to have white-box access to the model.  

- **Gradient Inversion Attacks (GIA):**  
  This WP targets federated learning, investigating the risk of an adversary reconstructing client data at the server by leveraging the global model and client updates.  

- **Synthetic Data Attacks:**  
  In this WP, adversaries only have access to a synthetic dataset generated from sensitive data. The goal is to infer information about the original dataset using only interactions with the synthetic data.  

Each leg follows core design principles: easy integration of new attacks, model agnosticism, and support for diverse data modalities. Currently, it supports tabular, image, text, and graph data, with time series integration underway.  


## Real world examples

Our [example portfolio](https://github.com/aidotse/LeakPro/tree/readme/examples) of real industry use cases cover four distinct data modalities: tabular, image, text, and graphs. The example portfolio is continuously improved and extended.

<div align="center">

<table>
  <tr>
    <td align="center" width="400" height="200">
      <strong>Length-of-stay Prediction</strong><br>
      <img src="./resources/los.png" alt="LOS" style="width:150px; height:150px;">
      <br>
      <a href="examples/use-cases/length-of-stay.md">length-of-stay.md</a>
      <div style="text-align: left;">
        MIA: ✅<br>
        MInvA: ❌<br>
        GIA: ✅</br>
        SynA: ✅
      </div>
    </td>
    <td align="center" width="400" height="200">
      <strong>Text Masking</strong><br>
      <img src="./resources/NER.png" alt="NER" style="width:150px; height:150px;">
      <br>
      <a href="examples/use-cases/text-masking.md">text-masking.md</a>
      <div style="text-align: left;">
        MIA: ✅<br>
        MInvA: ❌<br>
        GIA: ✅</br>
        SynA: ✅
      </div>
    </td>
  </tr>
  <tr>
    <td align="center" width="400" height="200">
      <strong>Camera Surveillance</strong><br>
      <img src="./resources/surveillance.png" alt="Surveillance" style="width:150px; height:150px;">
      <br>
      <a href="examples/use-cases/surveillance.md">surveillance.md</a>
      <div style="text-align: left;">
        MIA: ✅<br>
        MInvA: ❌<br>
        GIA: ✅</br>
        SynA: ❌
      </div>
    </td>
    <td align="center" width="400" height="200">
      <strong>Molecule Property Prediction</strong><br>
      <img src="./resources/graph.png" alt="Graph" style="width:150px; height:150px;">
      <br>
      <a href="examples/use-cases/molecule-property.md">molecule-property.md</a>
      <div style="text-align: left;">
        MIA: ✅<br>
        MInvA: ❌<br>
        GIA: ❌</br>
        SynA: ❌
      </div>
    </td>
  </tr>
</table>

</div>




## To install
0. **Clone repository**
`git clone https://github.com/aidotse/LeakPro.git`
1. **Navigate to the project repo**
`cd Leakpro`
2. **Install with pip**

   **CPU / CUDA (default):**
   ```bash
   pip install -e .[dev]
   ```

   **Habana Gaudi (HPU):** the Habana plugin requires the **CPU upstream** build of
   torch, not the default CUDA wheel that pip resolves from PyPI. Install torch
   manually first so pip respects the already-installed version:

   ```bash
   # Step 1 — CPU upstream torch (Habana requires this exact build variant)
   pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

   # Step 2 — LeakPro with HPU dev and runtime extras
   pip install -e ".[hpu,dev-hpu]"

   # Step 3 — remaining HPU runtime dependencies
   python -m leakpro.utils.hardware_setup --install
   ```

   > **Why step 1 is required:** `habana_frameworks` checks the torch build variant
   > at import time and raises an `AssertionError` if it finds a CUDA build
   > (`2.10.0+cu128`). pip cannot be told to prefer the CPU wheel via
   > `pyproject.toml`, so the wheel must be pre-installed before the extras are
   > resolved.
   >
   > **`habana-torch-plugin`** itself must be pulled from Habana's own package
   > index — it is not on PyPI. Follow the
   > [Habana installation guide](https://docs.habana.ai/en/latest/Installation_Guide/index.html)
   > before running the steps above.
   >
   > **HPU validation scope:** the device abstraction (`get_device()` / `mark_step()`)
   > is wired through the MIA and MInvA attack families, including the LOS, CIFAR,
   > celebA-HQ, celebA PLG-MI, and report-handler examples (and their webapp
   > handler copies), and has been validated on physical Gaudi hardware in
   > Habana's eager-mode default (the shipped default; lazy mode is not yet
   > validated, tracked in #449). The time-series MIA example now uses the same
   > device abstraction but has not yet been run on physical HPU hardware; the
   > `ts2vec` signal has no HPU backend upstream and always falls back to CPU on
   > non-CUDA hosts regardless of `LEAKPRO_DEVICE`. GIA remains **not** part of
   > this PR's HPU support and stays CUDA/CPU-only.

## How to run

LeakPro runs privacy attacks against a **target model** that you have already trained. You provide the model, your dataset, and a small handler class — LeakPro takes care of the rest, including training shadow models, executing attacks, and producing a PDF report.

A good starting point is the [CIFAR-10 example](https://github.com/aidotse/LeakPro/tree/main/examples/mia/cifar), which includes a ready-to-run notebook, a handler, and an [`audit.yaml`](https://github.com/aidotse/LeakPro/blob/main/examples/mia/cifar/audit.yaml). To run a different attack or tune parameters, edit the `attack_list` in `audit.yaml`:

```yaml
audit:
  random_seed: 1234
  attack_type: "mia"
  data_modality: "image"
  output_dir: "./leakpro_output"
  attack_list:
    - attack: lira
      num_shadow_models: 4

target:
  module_path: "./target_model_class.py"
  model_class: "MyModel"
  target_folder: "./target"
  data_path: "./data/dataset.npz"
```

LeakPro reads three files, none of which can execute code when loaded:

| File | What it holds | How to write it |
|---|---|---|
| `data_path` (`.npz`) | the population: a data array, a target array and your `UserDataset`'s extra parameters | `leakpro.utils.safe_io.save_population(path, data=..., targets=..., **params)` |
| `target_folder/target_model.pt` | the model's `state_dict()`, loaded with `torch.load(weights_only=True)` | `LeakPro.save_target_model(model, target_folder)` |
| `target_folder/model_metadata.json` | train/test indices, optimizer, loss, training results | `LeakPro.save_mia_metadata(LeakPro.make_mia_metadata(...), target_folder)` |

LeakPro never loads pickle files (`.pkl`). If you have artefacts from an older version, see
[MIGRATING_FROM_PICKLE.md](MIGRATING_FROM_PICKLE.md).

**Keep `output_dir` private.** LeakPro caches shadow models, logits and other attack state in
`output_dir` and reuses them in later audits. Loading them cannot execute code, but they are
trusted for the *results*: anyone who can write to that directory can swap a cached model and
change what the audit reports. Use a directory only the person running the audit can write to.

**One audit at a time per process.** Audits share process-wide state (the shadow and distillation
model handlers), so `run_audit()` raises `RuntimeError` while another audit runs in the same
process, and when a `LeakPro` object created later has replaced the handlers its attacks use.
Create each `LeakPro` object right before its `run_audit()`, and use separate processes to run
audits in parallel.

For full documentation see the **[LeakPro Wiki](https://github.com/aidotse/LeakPro/wiki)**:
- [Attack Modules overview](https://github.com/aidotse/LeakPro/wiki/Attack-Modules)
- [Membership Inference Attacks — implemented attacks & papers](https://github.com/aidotse/LeakPro/wiki/Membership-Inference-Attacks)
- [Running MIA Attacks — audit.yaml config reference for all MIA attacks](https://github.com/aidotse/LeakPro/wiki/Running-MIA-Attacks)

## To Contribute

### External contributors
1. **Fork the repository** by clicking "Fork" on the GitHub page
2. **Clone your fork, create a branch, and make your changes:**
`git clone https://github.com/<your-username>/LeakPro.git`
`git checkout -b my-feature-branch`
3. **Push to your fork:**
`git push origin my-feature-branch`
4. **Open a Pull Request** from your fork to `aidotse/LeakPro:main` and request a review — a maintainer will review and merge it

### Core team
0. **Ensure local repo is up-to-date:**
`git fetch origin`
2. **Create feature branch**
 `git checkout -b my-feature-branch`
3. **Make changes and commit:**
`git add . `
`git commit -m "Added new feature" `
4. **Ensure the local main is up to date:**
`git checkout main`
`git pull origin main`
5. **Merge main onto feature branch**
`git checkout my-feature-branch`
`git merge main`
6. **Resolve conflicts, add and commit.**
7. **Push your branch and open a Pull Request — PRs require at least one approval from another team member before merging**
`git push origin my-feature-branch`


## Research Outputs  
LeakPro has contributed to the research community by enabling empirical studies on privacy risks in machine learning. Selected publications include:  

- [Krüger et al., *Publishing Neural Networks in Drug Discovery Might Compromise Training Data Privacy*, J. Cheminf, 2025](https://arxiv.org/abs/2410.16975)  
- [Brännvall et al., *Targeted Obfuscation for Machine Learning*, arXiv, 2024](https://arxiv.org/abs/2501.11525)
- [Reimer A., *Privacy Risks in Text Masking Models for Anonymization*, MSc Thesis, Chalmers University of Technology, 2025](https://odr.chalmers.se/server/api/core/bitstreams/3c2efd19-5440-43f7-a25f-051313f99c60/content)
- [Lassila et al., *Practical Bayes-Optimal Membership Inference Attacks*, NeurIPS, 2025](https://neurips.cc/virtual/2025/loc/san-diego/poster/118144)
- [Valadi et al., *From Research to Reality: Feasibility of Gradient Inversion Attacks in Federated Learning*, arXiv, 2025](https://arxiv.org/abs/2508.19819v2)
- [Johansson et al., *Privacy Risks in Time Series Forecasting: User-and Record-Level Membership Inference*, arXiv, 2025](https://arxiv.org/abs/2509.04169)

## Credits
LeakPro draws inspiration from other works including
- [Murakonda S. K.,  Shokri .R, *ML Privacy Meter: Aiding Regulatory Compliance by Quantifying the Privacy Risks of Machine Learning*, arXiv, 2020](https://github.com/privacytrustlab/ml_privacy_meter)
- [Giomi, M. et al., *A Unified Framework for Quantifying Privacy Risk in Synthetic Data, arXiv, 2022*](https://github.com/statice/anonymeter)

## Funding  
LeakPro is funded by Sweden's innovation agency, Vinnova, under grant 2023-03000. The project is a collaboration between AI Sweden, RISE, Scaleout AB, Syndata AB, AstraZeneca AB, Sahlgrenska University Hopsital, and Region Halland, with the goal of advancing privacy-preserving machine learning and responsible AI deployment.

## License

This project is licensed under the **Apache License 2.0**. 

Copyright 2023-2026 **Lindholmen Science Park AB**.

For full legal texts and attributions, please refer to the [LICENSE](LICENSE) and [NOTICE](NOTICE) files.

## Attributions

### Images
* [Hospital icons created by Freepik - Flaticon](https://www.flaticon.com/free-icons/hospital)
* [Hospital bed icons created by vectorsmarket15 - Flaticon](https://www.flaticon.com/free-icons/hospital-bed)
* [Document icons created by Freepik - Flaticon](https://www.flaticon.com/free-icons/document)
* [Camera icons created by dreamicons - Flaticon](https://www.flaticon.com/free-icons/camera)
* [Molecule icons created by Freepik - Flaticon](https://www.flaticon.com/free-icons/molecule)
