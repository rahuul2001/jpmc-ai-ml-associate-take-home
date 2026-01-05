import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.utils import resample
from sklearn.metrics import precision_recall_curve

def ingest_and_scrub_census(source_path):
    header_definitions = [
        "age", "class_of_worker", "industry_code", "occupation_code", "education",
        "wage_per_hour", "enrolled_in_edu", "marital_status", "major_industry_code",
        "major_occupation_code", "race", "hispanic_origin", "sex", "union_member",
        "unemployment_reason", "employment_stat", "capital_gains", "capital_losses",
        "dividends", "tax_filer_stat", "region_prev_res", "state_prev_res",
        "household_stat", "household_summary", "weight", "migration_msa",
        "migration_reg", "migration_move_reg", "live_1_year_ago", "migration_sunbelt",
        "num_persons_worked", "family_members_under_18", "country_father",
        "country_mother", "country_self", "citizenship", "own_business",
        "vet_questionnaire", "vet_benefits", "weeks_worked", "year", "label"
    ]

    print(f"Loading data from {source_path}...")
    
    census_frame = pd.read_csv(source_path, header=None, names=header_definitions, na_values=' ?', skipinitialspace=True)

    print(f"Data Loaded: {census_frame.shape[0]} rows, {census_frame.shape[1]} columns")

    for attribute in census_frame.columns:
        if census_frame[attribute].dtype == 'object':
            census_frame[attribute] = census_frame[attribute].fillna(census_frame[attribute].mode()[0])
        else:
            census_frame[attribute] = census_frame[attribute].fillna(census_frame[attribute].median())
            
    return census_frame

def execute_income_modeling(census_frame):
    print("\n--- Starting Classification Task (Threshold Tuning) ---")
    
    modeling_frame = census_frame.copy()
    
    cat_encoder = LabelEncoder()
    for attribute in modeling_frame.select_dtypes(['object']).columns:
        if attribute == 'label':
            modeling_frame[attribute] = modeling_frame[attribute].apply(lambda x: 0 if '- 50000' in str(x) else 1)
        else:
            modeling_frame[attribute] = cat_encoder.fit_transform(modeling_frame[attribute].astype(str))

    features_matrix = modeling_frame.drop('label', axis=1)
    target_vector = modeling_frame['label']

    feat_train, feat_test, targ_train, targ_test = train_test_split(features_matrix, target_vector, test_size=0.2, random_state=42)

    combined_train_set = pd.concat([feat_train, targ_train], axis=1)
    low_income_grp = combined_train_set[combined_train_set.label == 0]
    high_income_grp = combined_train_set[combined_train_set.label == 1]
    
    boosted_high_income = resample(high_income_grp, replace=True, n_samples=len(low_income_grp), random_state=42) 
    balanced_training_set = pd.concat([low_income_grp, boosted_high_income])
    
    feat_train_up = balanced_training_set.drop('label', axis=1)
    targ_train_up = balanced_training_set['label']

    forest_predictor = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    forest_predictor.fit(feat_train_up, targ_train_up)

    likelihood_scores = forest_predictor.predict_proba(feat_test)[:, 1]

    print("\nFinding Optimal Threshold for Marketing...")
    print(f"{'Threshold':<10} | {'Recall (Capture)':<18} | {'Precision (Quality)':<20} | {'Accuracy (Overall)':<18}")
    print("-" * 80)

    for cutoff_val in [0.1, 0.2, 0.3, 0.4, 0.5]:
        adjusted_predictions = (likelihood_scores >= cutoff_val).astype(int)
        
        conf_mat = confusion_matrix(targ_test, adjusted_predictions)
        rec_score = conf_mat[1][1] / (conf_mat[1][0] + conf_mat[1][1])
        prec_score = conf_mat[1][1] / (conf_mat[0][1] + conf_mat[1][1])
        acc_rate = accuracy_score(targ_test, adjusted_predictions) 
        
        print(f"{cutoff_val:<10} | {rec_score:.2%} {'(Target)' if rec_score > 0.7 else '':<8} | {prec_score:.2%}{'':<14} | {acc_rate:.2%}")

    optimal_cutoff = 0.3
    print(f"\n--- Final Results using Threshold {optimal_cutoff} ---")
    final_decisions = (likelihood_scores >= optimal_cutoff).astype(int)
    
    conf_mat = confusion_matrix(targ_test, final_decisions)
    final_accuracy = accuracy_score(targ_test, final_decisions)
    
    print(f"Captured Wealthy People: {conf_mat[1][1]} (out of {conf_mat[1][0] + conf_mat[1][1]})")
    print(f"Missed Wealthy People:  {conf_mat[1][0]}")
    print(f"Final Recall:   {conf_mat[1][1] / (conf_mat[1][0] + conf_mat[1][1]):.2%}")
    print(f"Final Accuracy: {final_accuracy:.2%}")

    return forest_predictor, modeling_frame

def perform_audience_clustering(census_frame):
    print("\n--- Starting Segmentation Task ---")
    
    clustering_attributes = ['age', 'wage_per_hour', 'capital_gains', 'dividends', 'weeks_worked']
    
    cluster_input = census_frame[clustering_attributes].copy()

    std_scaler = StandardScaler()
    normalized_input = std_scaler.fit_transform(cluster_input)

    print("Running K-Means Clustering (k=4)...")
    cluster_engine = KMeans(n_clusters=4, random_state=42, n_init=10)
    group_labels = cluster_engine.fit_predict(normalized_input)
    
    profiled_frame = census_frame.copy()
    profiled_frame['Cluster_ID'] = group_labels
    
    print("\nSegment Profiles (Average Values):")
    segment_stats = profiled_frame.groupby('Cluster_ID')[clustering_attributes].mean()
    print(segment_stats)
    
    return segment_stats

if __name__ == "__main__":
    try:
        raw_population_data = ingest_and_scrub_census('census-bureau.data')
        
        trained_forest, processed_records = execute_income_modeling(raw_population_data)
        
        audience_profiles = perform_audience_clustering(raw_population_data)
        
        print("\nAnalysis Complete!")
        
    except FileNotFoundError:
        print("Error: The file 'census-bureau.data' was not found.")
        print("Please ensure the data file is in the same folder as this script.")