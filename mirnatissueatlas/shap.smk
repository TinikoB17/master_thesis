# SHAP values of the trained age models (AGE_MODELS in the Snakefile); settings in config.yaml, shap.
import re

SHAP_MODELS = {re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"): name for name in AGE_MODELS}

# One model: SHAP values per sample, importance table, summary and dependence figures
rule shap:
    input:
        model = lambda wc: AGE_MODELS[SHAP_MODELS[wc.model]][0],
        train = lambda wc: f"model_input_data/blood_healthy_age_{AGE_MODELS[SHAP_MODELS[wc.model]][1]}_train_train_stats.csv",
        test = lambda wc: f"model_input_data/blood_healthy_age_{AGE_MODELS[SHAP_MODELS[wc.model]][1]}_test_train_stats.csv"
    output:
        values = "test_output/shap/{model}_values.tsv",
        importance = "test_output/shap/{model}_importance.tsv",
        summary = "figures/shap/{model}_summary.svg",
        dependence = "figures/shap/{model}_dependence.svg"
    wildcard_constraints:
        model = "|".join(SHAP_MODELS)
    params:
        model_name = lambda wc: SHAP_MODELS[wc.model],
        samples = config["shap"]["samples"],
        background_size = config["shap"]["background_size"],
        max_display = config["shap"]["max_display"],
        n_dependence = config["shap"]["n_dependence"],
        seed = config["shap"]["seed"]
    script:
        "scripts/shap_analysis.py"

# All models: combined importance table and heatmap of the top features
rule shap_comparison:
    input:
        importance = expand("test_output/shap/{model}_importance.tsv", model=SHAP_MODELS)
    output:
        table = "test_output/shap/importance_all_models.tsv",
        heatmap = "figures/shap/importance_comparison.svg"
    params:
        models = list(SHAP_MODELS.values()),
        top_n = config["shap"]["top_n"]
    script:
        "scripts/shap_comparison.py"
