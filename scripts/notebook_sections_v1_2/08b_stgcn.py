class Graph:
    """
    Build spatial graph for 20-keypoint skeleton (17 COCO + 3 golf custom).
    Custom edges: wrists -> club_head -> club_tail -> ball
    """

    def __init__(self):
        self.num_nodes = 20

        self_loops = [(i, i) for i in range(self.num_nodes)]
        edges = [
            # Face
            (NOSE, L_EYE), (NOSE, R_EYE), (L_EYE, L_EAR), (R_EYE, R_EAR),
            # Upper body
            (L_SHOULDER, R_SHOULDER),
            (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
            (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
            # Torso
            (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP),
            # Lower body
            (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
            (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
            # Golf custom: wrists -> club -> ball
            (L_WRIST, CLUB_HEAD), (R_WRIST, CLUB_HEAD),
            (CLUB_HEAD, CLUB_TAIL), (CLUB_TAIL, BALL),
        ]
        self.edge_list = self_loops + edges
        self.center = 0  # nose as root
        self._build_graph()

    def _build_graph(self):
        adj_list = defaultdict(list)
        for u, v in self.edge_list:
            adj_list[u].append(v); adj_list[v].append(u)

        dist = {self.center: 0}
        q = deque([self.center])
        while q:
            u = q.popleft()
            for v in adj_list[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1; q.append(v)

        self.A = np.zeros((3, self.num_nodes, self.num_nodes), dtype=np.float32)
        edges_set = set(self.edge_list) | set((v, u) for u, v in self.edge_list)
        for u in range(self.num_nodes):
            for v in range(self.num_nodes):
                if u not in dist or v not in dist: continue
                if (u, v) in edges_set:
                    du, dv = dist[u], dist[v]
                    if du == dv:      self.A[0, u, v] = 1
                    elif du < dv:     self.A[1, u, v] = 1
                    else:             self.A[2, u, v] = 1

        for k in range(3):
            D = np.sum(self.A[k], axis=1) + 1e-6
            self.A[k] = np.diag(1.0 / np.sqrt(D)) @ self.A[k] @ np.diag(1.0 / np.sqrt(D))

    def get_adjacency(self):
        return torch.from_numpy(self.A).float()


class STGCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, A, temporal_kernel=9, stride=1, dropout=0.3):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=True)
        self.spatial_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.temporal_conv = nn.Conv2d(out_channels, out_channels,
                                       kernel_size=(temporal_kernel, 1),
                                       stride=(stride, 1),
                                       padding=(temporal_kernel // 2, 0))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels))
        else:
            self.residual = nn.Identity()

    def forward(self, x):
        residual = self.residual(x)
        A_sum = self.A.sum(dim=0)
        x = torch.einsum('nctv,vw->nctw', x, A_sum)
        x = self.spatial_conv(x)
        x = self.temporal_conv(x)
        x = self.bn(x)
        return self.dropout(self.relu(x + residual))


class STGCNClassifier(nn.Module):
    """ST-GCN for 20-keypoint skeleton (v1.2)."""

    def __init__(self, num_classes=NUM_CLASSES, in_channels=3, num_nodes=NUM_KEYPOINTS,
                 layers=STGCN_LAYERS, temporal_kernel=STGCN_TEMPORAL_KERNEL, dropout=STGCN_DROPOUT):
        super().__init__()
        graph = Graph()
        A = graph.get_adjacency()
        self.register_buffer('A_base', A)
        self.input_bn = nn.BatchNorm2d(in_channels)
        self.blocks = nn.ModuleList()
        for i, (in_ch, out_ch) in enumerate(layers):
            stride = 2 if i == 0 else 1
            self.blocks.append(STGCNBlock(in_ch, out_ch, A.clone(), temporal_kernel, stride, dropout))
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        final_ch = layers[-1][1]
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(final_ch, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, num_classes))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.input_bn(x)
        for block in self.blocks: x = block(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)
