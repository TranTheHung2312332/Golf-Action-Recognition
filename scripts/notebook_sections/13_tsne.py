@torch.no_grad()
def extract_embeddings(model, dataloader, model_type, device=DEVICE):
    """Extract embeddings from the layer before the final classifier."""
    model.eval()
    embeddings = []
    labels = []

    for batch in dataloader:
        if model_type == 'stgcn':
            x = batch["keypoints_stgcn"].to(device)
        else:
            x = batch["keypoints_lstm"].to(device)

        labels.extend(batch["label"].numpy())

        if model_type == 'stgcn':
            x = model.input_bn(x)
            for block in model.blocks:
                x = block(x)
            x = model.gap(x).flatten(1)  # (B, 256)
            emb = x.cpu().numpy()
        else:
            x = model.input_proj(x)
            x, _ = model.lstm(x)
            x, _ = model.attention(x, x, x)
            emb = x.mean(dim=1).cpu().numpy()  # (B, 512)

        embeddings.append(emb)

    return np.concatenate(embeddings), np.array(labels)


def plot_tsne(embeddings, labels, class_names, title, ax=None):
    if embeddings.shape[0] > 1000:
        # Sample for faster t-SNE
        idx = np.random.choice(len(embeddings), 1000, replace=False)
        embeddings = embeddings[idx]
        labels = labels[idx]

    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, n_iter=1000)
    emb_2d = tsne.fit_transform(embeddings)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    colors = ['#FF6B6B', '#4ECDC4']  # swing=red, putt=teal
    for i, cls_name in enumerate(class_names):
        mask = labels == i
        ax.scatter(
            emb_2d[mask, 0], emb_2d[mask, 1],
            c=colors[i], label=cls_name, alpha=0.6, s=30
        )

    ax.set_title(title)
    ax.legend()
    return ax


# Plot t-SNE for both models
if 'models_to_eval' in dir() and models_to_eval:
    fig_tsne, axes_tsne = plt.subplots(1, len(models_to_eval), figsize=(8*len(models_to_eval), 6))
    if len(models_to_eval) == 1:
        axes_tsne = [axes_tsne]

    for i, (model, name, history) in enumerate(models_to_eval):
        emb, lab = extract_embeddings(model, val_loader, name)
        plot_tsne(emb, lab, CLASS_NAMES, f'{name.upper()} t-SNE Embeddings', ax=axes_tsne[i])

    tsne_path = ARTIFACT_DIR / "tsne_visualization.png"
    fig_tsne.savefig(tsne_path, dpi=150, bbox_inches='tight')
    print(f"Saved t-SNE: {tsne_path}")
    plt.show()
