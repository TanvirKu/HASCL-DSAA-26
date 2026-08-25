
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, SAGPooling, TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
import math
from torch_geometric.data import DataLoader
from torch_scatter import scatter_mean
import random
import os

class CohesivePool(torch.nn.Module):
    def __init__(self, num_features, nhid, pooling_ratio=0.5):
        super().__init__()
        self.conv_type = 'GCN'
        self.pool_type = 'SAG'
        
        if self.conv_type == 'GCN':
            self.conv1 = GCNConv(num_features, nhid)
            self.conv2 = GCNConv(nhid, nhid)
        elif self.conv_type == 'GAT':
            self.heads = 1
            self.conv1 = GATConv(num_features, nhid, heads=self.heads, concat=True)
            self.conv2 = GATConv(nhid * self.heads, nhid, heads=self.heads, concat=True)
        elif self.conv_type == 'SAGE':
            self.conv1 = SAGEConv(num_features, nhid)
            self.conv2 = SAGEConv(nhid, nhid)

        self.subgraph_conv = GCNConv(nhid, nhid)
        
        if self.pool_type  == 'SAG':
            self.pool = SAGPooling(nhid, ratio=pooling_ratio)
        elif self.pool_type == 'TopK':
            self.pool = TopKPooling(nhid, ratio=pooling_ratio)

        self.nhid = nhid  # Store hidden dimension

    def forward(self, data):
        # Generate node embeddings
        x1 = F.relu(self.conv1(data.x, data.edge_index))
        x = F.relu(self.conv2(x1, data.edge_index))  # [num_nodes, nhid]
       
        # Process with SAGPooling
        x_pool, edge_index, _, batch, perm, _ = self.pool(x1, data.edge_index)
                
        # Create fixed-size subgraph embedding
        subgraph_emb1 = torch.cat([
            gmp(x_pool, batch),  # [1, nhid]
            gap(x_pool, batch)    # [1, nhid]
        ], dim=1)  # [1, nhid*2]
        
        x_sub = F.relu(self.subgraph_conv(x_pool, edge_index))
        subgraph_emb2 = torch.cat([
            gmp(x_sub, batch),  # [1, nhid]
            gap(x_sub, batch)    # [1, nhid]
        ], dim=1)  # [1, nhid*2]
        
        return x, (subgraph_emb1 + subgraph_emb2), edge_index, perm, batch

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, embed_dim, num_heads = 2):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = torch.nn.Linear(embed_dim, 3*embed_dim)
        self.out = torch.nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value):
        B = query.size(0)
        qkv = self.qkv(query).reshape(B, -1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, -1, self.embed_dim)
        return self.out(out)

class RealNVPBlock(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.s = nn.Sequential(nn.Linear(dim//2, hidden), nn.ReLU(), nn.Linear(hidden, dim//2))
        self.t = nn.Sequential(nn.Linear(dim//2, hidden), nn.ReLU(), nn.Linear(hidden, dim//2))
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        s = torch.tanh(self.s(x1)) * 2.0          # clamp ? exp(s) bounded
        t = self.t(x1)
        y = torch.cat([x1, x2 * torch.exp(s) + t], dim=-1)
        return y

class Swap(nn.Module):
    def forward(self, z): return torch.flip(z, dims=[-1])

class FlowAugmentor(nn.Module):
    def __init__(self, dim, hidden=128, n_blocks=2, device=None):
        super().__init__()
        blocks = []
        for _ in range(n_blocks):
            blocks += [RealNVPBlock(dim, hidden), Swap()]
        self.blocks = nn.ModuleList(blocks)
        if device is not None:
            self.to(device)  # moves all submodules
    def forward(self, x, sigma):
        z = x + sigma * torch.randn_like(x)  # diffusion noise level
        for b in self.blocks: z = b(z)
        return z


class NodeClassifier(torch.nn.Module):
    def __init__(self, num_features, nhid, num_classes, pooling_ratio = 0.5, num_layers = 2 , num_heads = 2, contrastive_learning = True, sigma_pos = 0.03, sigma_neg = 0.2):
        super().__init__()
        self.cacos = CohesivePool(num_features, nhid, pooling_ratio=pooling_ratio)
        self.subgraph_attention = MultiHeadSelfAttention(nhid * 2, num_heads = num_heads)  # Match pooled dim
        self.num_layers = num_layers
        self.nhid = nhid
        self.contrastive_learning = contrastive_learning
        self.marginloss = torch.nn.MarginRankingLoss(0.5)
        # hyperparams for noise
        self.sigma_pos = sigma_pos     # close (positive) diffusion
        self.sigma_neg = sigma_neg    # diverse (negative) diffusion
        
        self.shift = True
        self.grace = False
        self.mvgrl = False
        
        if self.mvgrl:
            self.grace = False
        
        if self.grace: 
            self.initial_conv = GCNConv(num_features, nhid)
            
        self.middle_convs = torch.nn.ModuleList() 
        
        if (num_layers - 2) > 0: 
            ### For increasing Layers
            self.middle_convs.append(GCNConv(nhid, nhid))
            for i in range(1, self.num_layers-2):
                self.middle_convs.append(GCNConv(nhid, nhid))
            self.conv_final = GCNConv(nhid, num_classes)
        else:
            #self.conv_final = GCNConv(nhid * 3, num_classes)
            self.conv_final = GCNConv(nhid, num_classes)

    def forward(self, data, epoch = 0):
        all_subgraphs = data.subgraphs
        if not all_subgraphs:
            raise ValueError("No subgraphs found in graph")

        subgraph_info = []
        all_original_edge_indices = []
        
        if self.grace:
            intial_node_embs = F.relu(self.initial_conv(data.x, data.edge_index))
            
        for subg in all_subgraphs:
            # Get node emb (nhid) and subgraph emb (nhid*2)
            node_embs, subgraph_emb, edge_index, perm, _ = self.cacos(subg)
            
            ######### Mapping for testing ##############################
            # Get original node indices for the pooled subgraph
            original_node_indices = subg.original_node_indices[perm]  # [num_pooled_nodes]

            # Map edge indices to original graph's node IDs
            original_edge_index = original_node_indices[edge_index]  # [2, num_edges]
            all_original_edge_indices.append(original_edge_index.cpu())
            # print(original_edge_index)
            #############################################################
            
            subgraph_info.append({
                'node_embs': node_embs,
                'subgraph_emb': subgraph_emb.squeeze(0),  # Remove batch dim
                'mapping': subg.original_node_indices
            })
            
        torch.save(all_original_edge_indices, f"Subs_original_edge_indices.pt")
        # Stack subgraph embeddings (now all [nhid*2])
        subgraph_embeddings = torch.stack([info['subgraph_emb'] for info in subgraph_info])  # [num_subgraphs, nhid*2]
        attended_subgraphs = subgraph_embeddings
        
        
        # Aggregate node + subgraph features
        #global_emb = torch.zeros(data.num_nodes, self.nhid * 3, device=data.x.device)
        global_emb = torch.zeros(data.num_nodes, self.nhid, device=data.x.device)
        counts = torch.zeros(data.num_nodes, device=data.x.device)
        
        n = -1
                
        if self.contrastive_learning and self.shift:
            n = len(subgraph_info)
            subgraph_idx_list = [idx for idx, info in enumerate(subgraph_info)]
            shift_ = math.floor(n / 2)
            shifted_subgraph_idx_list = subgraph_idx_list[shift_:] + subgraph_idx_list[:shift_]
            # Mapping original index to shifted index
            subgraph_idx_mapping = {original: shifted for original, shifted in zip(subgraph_idx_list, shifted_subgraph_idx_list)}
        
        # print("Mapping Dictionary:", subgraph_idx_mapping)
        total_contrastive_loss = 0.0
  
        for idx, info in enumerate(subgraph_info):
            subg_emb = attended_subgraphs[idx]  # [nhid*2]
            ##subg_emb = subg_emb
            node_embs = info['node_embs']  # [num_subgraph_nodes, nhid]
            mapping = info['mapping']  # Original node indices
            
            pos_view = None
            neg_view = None
            
            if self.contrastive_learning:
            
                ##### Embedding corruption using shift or noise
                if self.shift:
                    maaping_subg_idx = subgraph_idx_mapping[idx]
                    mapping_subg_emb = attended_subgraphs[maaping_subg_idx]  ### mapping_subg_emb  ==  corrupt_subgraph_emb
                    
                    pos_view = subgraph_emb
                    neg_view = mapping_subg_emb 
                else:
                    # subgraph embeddings are [nhid*2], node embeddings are [nhid]
                    self.flow_pos_subg = FlowAugmentor(dim=self.nhid*2, hidden=128, n_blocks=2, device = subg_emb.device)
                    self.flow_neg_subg = FlowAugmentor(dim=self.nhid*2, hidden=128, n_blocks=2, device = subg_emb.device)
                                        
                    pos_view = self.flow_pos_subg(subg_emb.unsqueeze(0), sigma=self.sigma_pos).squeeze(0)
                    neg_view = self.flow_neg_subg(subg_emb.unsqueeze(0), sigma=self.sigma_neg).squeeze(0)
                
                total_contrastive_loss += self.contrastive_margin_loss(node_embs, pos_view, neg_view)
   
            # Concatenate features
            combined = torch.cat([node_embs[:len(mapping)]], dim=1)  # [num_nodes, nhid]
     
            # Update global embeddings
            global_emb[mapping] += combined
            counts[mapping] += 1
            
        if (self.num_layers - 2) > 0:
            global_emb = F.relu(self.middle_convs[0](global_emb, data.edge_index))
            for i in range(1, self.num_layers-2):
                global_emb = F.relu(self.middle_convs[i](global_emb, data.edge_index))
        else:
            global_emb = global_emb
            
        #print(f"Shape of Global Embedding: {global_emb.shape}")
        return F.log_softmax(self.conv_final(global_emb, data.edge_index), dim=-1), global_emb, total_contrastive_loss/n
    
    
    def contrastive_margin_loss(self, node_embs, subgraph_emb, corrupt_subgraph_emb):
            
        node_embs_dimension = node_embs.size(1)
        
        if subgraph_emb.dim() == 1:
            subgraph_emb = subgraph_emb.unsqueeze(0)
        if corrupt_subgraph_emb.dim() == 1:
            corrupt_subgraph_emb = corrupt_subgraph_emb.unsqueeze(0)
    
        subgraph_emb = subgraph_emb[:, :node_embs_dimension]
        corrupt_subgraph_emb = corrupt_subgraph_emb[:, :node_embs_dimension]
    
        #print(node_embs_dimension, subgraph_emb.shape)
    
        logits_aa = torch.sigmoid(torch.sum(node_embs * subgraph_emb, dim=-1))
        logits_ab = torch.sigmoid(torch.sum(node_embs * corrupt_subgraph_emb, dim=-1))
    
        TotalLoss = 0.0
        ones = torch.ones(logits_aa.size(0), device=logits_aa.device)
        TotalLoss += self.marginloss(logits_aa, logits_ab, ones)
    
        return TotalLoss
        

