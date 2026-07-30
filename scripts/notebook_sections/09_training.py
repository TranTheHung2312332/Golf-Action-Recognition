class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance and hard examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017)
    """

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # class weights tensor (num_classes,)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets)
            focal_loss = at * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class EarlyStopping:
    """Early stopping with model checkpointing."""

    def __init__(self, patience=EARLY_STOP_PATIENCE, min_delta=1e-4, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0
        self.should_stop = False
        self.best_state = None

    def __call__(self, score, model, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

    def load_best(self, model):
        model.load_state_dict(self.best_state)
        return model


def train_epoch(model, dataloader, optimizer, criterion, device, model_type='lstm'):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch in pbar:
        if model_type == 'stgcn':
            x = batch["keypoints_stgcn"].to(device)  # (B, C, T, V)
        else:
            x = batch["keypoints_lstm"].to(device)    # (B, T, V*C)

        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy


@torch.no_grad()
def validate_epoch(model, dataloader, criterion, device, model_type='lstm'):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in dataloader:
        if model_type == 'stgcn':
            x = batch["keypoints_stgcn"].to(device)
        else:
            x = batch["keypoints_lstm"].to(device)

        labels = batch["label"].to(device)
        logits = model(x)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    return avg_loss, accuracy, precision, recall, f1, all_preds, all_labels


def train_model(
    model,
    train_loader,
    val_loader,
    model_type,
    num_epochs=NUM_EPOCHS,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    class_weights=None,
    device=DEVICE,
    checkpoint_dir=CHECKPOINT_DIR,
):
    model = model.to(device)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Focal Loss với class weights — tập trung vào hard examples
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    # LR scheduler with warm restarts
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=15, T_mult=2, eta_min=lr * 0.01
    )

    # Early stopping
    early_stopping = EarlyStopping(patience=EARLY_STOP_PATIENCE)

    # History tracking
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [],
        'lr': [],
    }

    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} -- {count_parameters(model):,} params")
    print(f"Batch size: {train_loader.batch_size}, Epochs: {num_epochs}")
    print(f"LR: {lr}, Weight decay: {weight_decay}")
    print(f"{'='*60}\n")

    for epoch in range(num_epochs):
        # Linear warmup
        if epoch < WARMUP_EPOCHS:
            warmup_lr = lr * (epoch + 1) / WARMUP_EPOCHS
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, model_type
        )

        # Validate
        val_loss, val_acc, val_prec, val_rec, val_f1, val_preds, val_labels = validate_epoch(
            model, val_loader, criterion, device, model_type
        )

        # Scheduler step (after warmup)
        if epoch >= WARMUP_EPOCHS:
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        # Log
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)

        print(
            f"Epoch {epoch+1:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_f1:.3f} | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping check (monitor val F1)
        if early_stopping(val_f1, model, epoch):
            print(f"\nEarly stopping at epoch {epoch+1}, best F1: {early_stopping.best_score:.4f}")
            break

    # Load best model
    model = early_stopping.load_best(model)

    # Save checkpoint
    model_path = checkpoint_dir / f"{model_type}_best.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'best_f1': early_stopping.best_score,
        'best_epoch': early_stopping.best_epoch,
        'history': history,
        'model_type': model_type,
    }, model_path)
    print(f"Saved best model to {model_path}")

    return model, history
