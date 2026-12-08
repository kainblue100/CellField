.libPaths("~/R/library")
library(ggplot2)
library(patchwork)
library(viridis)
library(dplyr)

theme_nature <- function() {
  theme_classic(base_family = "sans") +
    theme(
      text = element_text(size = 8),
      axis.title = element_text(size = 9),
      axis.text = element_text(size = 7),
      axis.line = element_line(linewidth = 0.5),
      axis.ticks = element_line(linewidth = 0.5),
      legend.position = "right",
      legend.text = element_text(size = 6),
      legend.key.size = unit(0.3, "cm"),
      plot.margin = unit(c(2, 2, 2, 2), "mm")
    )
}

rdir <- "/mnt/storage/bzhang/CellField/cellfield/tutorials/r_data"
docs <- "/mnt/storage/bzhang/CellField/cellfield/docs"

# === Figure 2: gene expression ===
pcc <- read.csv(file.path(rdir, "pcc.csv"))
mean_pcc <- mean(pcc$pcc)

p1 <- ggplot(pcc, aes(x = pcc)) +
  geom_histogram(bins = 50, fill = "#4f8cff", color = "white", alpha = 0.9) +
  geom_vline(xintercept = mean_pcc, linetype = "dashed", color = "#D1495B") +
  labs(x = "Per-gene Pearson r", y = "Number of genes") +
  theme_nature()

top10 <- pcc %>% arrange(desc(pcc)) %>% head(10)
p2 <- ggplot(top10, aes(x = reorder(gene, pcc), y = pcc)) +
  geom_bar(stat = "identity", fill = "#34d399", color = "white", width = 0.7) +
  coord_flip() +
  labs(x = NULL, y = "Pearson r") +
  theme_nature()

comp <- data.frame(
  method = c("GHIST (spot)", "CellField (single-cell)", "CellField (spot)"),
  pcc = c(0.16, 0.133, 0.364),
  color = c("#EDAE49", "#4C8DB8", "#2A9D8F")
)
p3 <- ggplot(comp, aes(x = method, y = pcc, fill = method)) +
  geom_col(width = 0.6, color = "white") +
  scale_fill_manual(values = comp$color, guide = "none") +
  geom_text(aes(label = sprintf("%.3f", pcc)), vjust = -0.3, size = 2.5, fontface = "bold") +
  ylim(0, 0.42) +
  labs(x = NULL, y = "Mean per-gene PCC") +
  theme_nature() +
  theme(axis.text.x = element_text(size = 6))

fig2 <- p1 + p2 + p3 + plot_layout(ncol = 3)
ggsave(file.path(docs, "fig_gene_r.png"), fig2, width = 7.2, height = 2.6, dpi = 300)
ggsave(file.path(docs, "fig_gene_r.pdf"), fig2, width = 7.2, height = 2.6)
cat("saved fig_gene_r\n")

# === Figure 3b: UMAP (LuCA 51 types) ===
u_gt <- read.csv(file.path(rdir, "umap_gt.csv"))
u_pd <- read.csv(file.path(rdir, "umap_pred.csv"))
n_ct <- length(unique(u_gt$celltype))

p4 <- ggplot(u_gt, aes(x = x, y = y, color = celltype)) +
  geom_point(size = 0.3, alpha = 0.7) +
  scale_color_viridis_d(option = "D") +
  labs(title = "Ground truth (LuCA)") +
  theme_nature() +
  theme(legend.position = "none", axis.text = element_blank(), axis.ticks = element_blank(), axis.title = element_blank())

p5 <- ggplot(u_pd, aes(x = x, y = y, color = celltype)) +
  geom_point(size = 0.3, alpha = 0.7) +
  scale_color_viridis_d(option = "D") +
  labs(title = "CellField predicted (LuCA)") +
  theme_nature() +
  theme(legend.position = "right", axis.text = element_blank(), axis.ticks = element_blank(), axis.title = element_blank())

fig3 <- p4 + p5 + plot_layout(ncol = 2)
ggsave(file.path(docs, "fig_umap_r.png"), fig3, width = 7.2, height = 3.4, dpi = 300)
ggsave(file.path(docs, "fig_umap_r.pdf"), fig3, width = 7.2, height = 3.4)
cat("saved fig_umap_r\n")
