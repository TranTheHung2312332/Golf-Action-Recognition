print("\n" + "="*60)
print("FINAL REPORT")
print("="*60)

print(f"\nDataset: {len(train_dataset) + len(val_dataset)} sequences")
print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}")
print(f"  Classes: {CLASS_NAMES}")

for model, name, history in models_to_eval:
    preds, labels, probs = get_predictions(model, val_loader, name)
    acc = accuracy_score(labels, preds)
    prec_per, rec_per, f1_per, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    print(f"\n{name.upper()} ({count_parameters(model):,} params):")
    print(f"  Accuracy: {acc:.4f}")
    for j, cls_name in enumerate(CLASS_NAMES):
        print(f"  {cls_name}: P={prec_per[j]:.3f} R={rec_per[j]:.3f} F1={f1_per[j]:.3f}")

# Ensemble report
if 'ensemble_preds' in dir():
    ensemble_acc = accuracy_score(ensemble_labels, ensemble_preds)
    ensemble_prec_per, ensemble_rec_per, ensemble_f1_per, _ = precision_recall_fscore_support(
        ensemble_labels, ensemble_preds, average=None, zero_division=0
    )
    print(f"\nENSEMBLE LSTM+ST-GCN ({count_parameters(lstm_model) + count_parameters(stgcn_model):,} total params):")
    print(f"  Accuracy: {ensemble_acc:.4f}")
    for j, cls_name in enumerate(CLASS_NAMES):
        print(f"  {cls_name}: P={ensemble_prec_per[j]:.3f} R={ensemble_rec_per[j]:.3f} F1={ensemble_f1_per[j]:.3f}")

print(f"\nArtifacts saved to: {ARTIFACT_DIR}")
for f in sorted(ARTIFACT_DIR.rglob("*")):
    if f.is_file() and f.suffix in ['.pt', '.png', '.csv']:
        size_kb = f.stat().st_size / 1024
        print(f"  {f.relative_to(ARTIFACT_DIR)} ({size_kb:.1f} KB)")

print("\nDone!")
