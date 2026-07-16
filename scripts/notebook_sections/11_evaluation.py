@torch.no_grad()
def get_predictions(model, dataloader, model_type, device=DEVICE):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in dataloader:
        if model_type == 'stgcn':
            x = batch["keypoints_stgcn"].to(device)
        else:
            x = batch["keypoints_lstm"].to(device)

        labels = batch["label"].to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)

        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(labels, preds, class_names, title, ax=None):
    cm = confusion_matrix(labels, preds, normalize='true')
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        vmin=0, vmax=1, ax=ax
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    return ax


def plot_training_history(histories, model_names, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for name, history in zip(model_names, histories):
        epochs = range(1, len(history['train_loss']) + 1)
        axes[0, 0].plot(epochs, history['train_loss'], label=f'{name} train')
        axes[0, 0].plot(epochs, history['val_loss'], '--', label=f'{name} val')
        axes[0, 1].plot(epochs, history['train_acc'], label=f'{name} train')
        axes[0, 1].plot(epochs, history['val_acc'], '--', label=f'{name} val')
        axes[1, 0].plot(epochs, history['val_f1'], label=name)

    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title('Validation F1 (macro)')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].axis('off')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


# ===== Train LSTM Baseline =====
# Only run if data loaders were created successfully
if 'train_loader' not in dir() or 'val_loader' not in dir():
    print("\n" + "="*60)
    print("SKIPPING TRAINING: DataLoaders not available.")
    print("Fix the errors in Section 10 first (check METADATA_CSV path).")
    print("="*60)
    lstm_model, lstm_history = None, None
    stgcn_model, stgcn_history = None, None
    models_to_eval = []
else:
    print("\n" + "="*60)
    print("TRAINING LSTM BASELINE")
    print("="*60)

    lstm_model = LSTMAttentionClassifier(num_classes=NUM_CLASSES)
    print(f"LSTM params: {count_parameters(lstm_model):,}")

    lstm_model, lstm_history = train_model(
        model=lstm_model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_type='lstm',
        class_weights=class_weights,
    )

    # ===== Train ST-GCN =====
    print("\n" + "="*60)
    print("TRAINING ST-GCN")
    print("="*60)

    stgcn_model = STGCNClassifier(num_classes=NUM_CLASSES)
    print(f"ST-GCN params: {count_parameters(stgcn_model):,}")

    stgcn_model, stgcn_history = train_model(
        model=stgcn_model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_type='stgcn',
        class_weights=class_weights,
    )

    # ===== Comparison on validation set =====
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)

    models_to_eval = [
        (lstm_model, 'lstm', lstm_history),
        (stgcn_model, 'stgcn', stgcn_history),
    ]

    histories = []
    model_names = []

    fig_cm, axes_cm = plt.subplots(1, 2, figsize=(12, 5))

    for i, (model, name, history) in enumerate(models_to_eval):
        preds, labels, probs = get_predictions(model, val_loader, name)

        acc = accuracy_score(labels, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )

        print(f"\n{name.upper()}:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1 (macro):{f1:.4f}")
        print(f"  Params:    {count_parameters(model):,}")

        # Per-class metrics
        prec_per, rec_per, f1_per, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        print(f"\n  Per-class metrics:")
        for j, cls_name in enumerate(CLASS_NAMES):
            print(f"    {cls_name:8s}: P={prec_per[j]:.3f} R={rec_per[j]:.3f} F1={f1_per[j]:.3f} (n={support[j]})")

        # Confusion matrix
        plot_confusion_matrix(
            labels, preds, CLASS_NAMES,
            f'{name.upper()} Confusion Matrix', ax=axes_cm[i]
        )

        histories.append(history)
        model_names.append(name.upper())

    plt.tight_layout()
    cm_path = ARTIFACT_DIR / "confusion_matrices.png"
    fig_cm.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved confusion matrices: {cm_path}")
    plt.show()

    # Training history plot
    history_path = ARTIFACT_DIR / "training_history.png"
    plot_training_history(histories, model_names, save_path=history_path)
    print(f"Saved training history: {history_path}")

    # Summary table
    summary_rows = []
    for model, name, history in models_to_eval:
        preds, labels, probs = get_predictions(model, val_loader, name)
        prec_per, rec_per, f1_per, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        summary_rows.append({
            'Model': name.upper(),
            'Params': count_parameters(model),
            'Accuracy': accuracy_score(labels, preds),
            'F1 (macro)': f1_per.mean(),
            'F1 swing': f1_per[0],
            'F1 putt': f1_per[1],
            'Best epoch': history['val_f1'].index(max(history['val_f1'])) + 1,
        })

    summary_df = pd.DataFrame(summary_rows)
    print("\nSummary:")
    display(summary_df)
    summary_df.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)
