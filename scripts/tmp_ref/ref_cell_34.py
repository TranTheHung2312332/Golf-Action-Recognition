# ===================================================================
# 12. TEST EVALUATION (CHẠY SAU KHI ĐÃ TRAIN XONG)
# ===================================================================

print("--- BUILDING TEST DATASET ---")
test_dataset, test_seqs, test_meta = build_single_dataset(
    metadata_csv=TEST_METADATA_CSV,
    video_dir=TEST_VIDEO_DIR,
    pose_model=pose_model,
    league_filter=None,  # Không cần lọc giải đấu cho tập Test
    cache_dir=EXTRACTED_SEQUENCES_DIR,
    cache_prefix="test",
    augment=False
)

if test_dataset is not None:
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss()

    print("\n" + "="*60)
    print("TEST SET EVALUATION RESULTS")
    print("="*60)

    for m_type in ['lstm', 'stgcn']:
        model_path = CHECKPOINT_DIR / f"{m_type}_best.pt"
        if not model_path.exists():
            print(f"Không tìm thấy file trọng số cho mô hình: {m_type.upper()}")
            continue

        if m_type == 'lstm':
            model = LSTMAttentionClassifier()
        else:
            model = STGCNClassifier()

        checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(DEVICE)

        test_loss, test_acc, test_prec, test_rec, test_f1, test_preds, test_labels = validate_epoch(
            model, test_loader, criterion, DEVICE, m_type
        )

        print(f"\n--- {m_type.upper()} ---")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Accuracy:  {test_acc:.4f}")
        print(f"  Precision: {test_prec:.4f}")
        print(f"  Recall:    {test_rec:.4f}")
        print(f"  F1 Score:  {test_f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES))
else:
    print("Không thể tải tập TEST. Hãy kiểm tra lại thư mục video test và file test_ds.csv.")