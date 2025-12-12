import gzip
import numpy as np
import matplotlib.pyplot as plt
import os


def main():
    input_path = os.path.join("data", "facies.npy.gz")
    output_dir = os.path.join("data", "facies")

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading {input_path}...")
    # Load data
    try:
        with gzip.GzipFile(input_path, 'r') as f:
            data = np.load(f)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    print(f"Data shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    print(f"Min: {data.min()}, Max: {data.max()}")

    # Assuming data is (N, H, W) or (N, C, H, W)
    sample_shape = data.shape[1:]
    if len(sample_shape) == 2:
        h, w = sample_shape
    elif len(sample_shape) == 3:
        # Assuming channel first or last, usually we want H, W
        if sample_shape[0] in [1, 3]: # (C, H, W)
             h, w = sample_shape[1], sample_shape[2]
        else: # (H, W, C)
             h, w = sample_shape[0], sample_shape[1]
    else:
        h, w = "unknown", "unknown"

    print(f"Sample Height: {h}, Width: {w}")

    num_samples = 5

    print(f"Extracting {num_samples} samples to {output_dir}...")
    
    # Save individual files
    for i in range(num_samples):
        sample = data[i]
        output_file = os.path.join(output_dir, f'sample_{i}.npy')
        np.save(output_file, sample)
    
    print("Extraction complete.")

    # Plot random samples
    num_plots = 5
    if num_samples < num_plots:
        num_plots = num_samples
        
    indices = np.random.choice(num_samples, num_plots, replace=False)
    print(f"Plotting samples: {indices}")

    fig, axes = plt.subplots(1, num_plots, figsize=(15, 5))
    if num_plots == 1:
        axes = [axes]

    for i, (ax, idx) in enumerate(zip(axes, indices)):
        img = data[idx]
        
        # Handle dimensions (C, H, W) -> (H, W, C)
        if img.ndim == 3 and img.shape[0] in [1, 3]:
             img = img.transpose(1, 2, 0)
        
        img = img.squeeze()
        
        # Plot
        # Binary 0/1, use gray map
        im = ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'Sample {idx}')
        ax.axis('off')
        
    plt.tight_layout()
    plot_path = 'random_facies_samples.png'
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    main()
