# Different class weighting strategies for Naive Bayes

def calculate_class_weights(class_counts, method='balanced'):
    """
    Calculate class weights using different strategies
    
    Args:
        class_counts: dict of {class: count}
        method: 'balanced', 'inverse', 'log_balanced', or custom dict
    """
    total_samples = sum(class_counts.values())
    n_classes = len(class_counts)
    
    if method == 'balanced':
        # sklearn style: n_samples / (n_classes * class_count)
        return {c: total_samples / (n_classes * count) 
                for c, count in class_counts.items()}
    
    elif method == 'inverse':
        # Simple inverse frequency
        return {c: total_samples / count 
                for c, count in class_counts.items()}
    
    elif method == 'log_balanced':
        # Logarithmic balancing (less aggressive)
        import math
        weights = {c: math.log(total_samples / count) 
                  for c, count in class_counts.items()}
        # Normalize to sum to n_classes
        total_weight = sum(weights.values())
        return {c: w * n_classes / total_weight 
                for c, w in weights.items()}
    
    elif method == 'sqrt_balanced':
        # Square root balancing (moderate)
        import math
        weights = {c: math.sqrt(total_samples / count) 
                  for c, count in class_counts.items()}
        # Normalize
        total_weight = sum(weights.values())
        return {c: w * n_classes / total_weight 
                for c, w in weights.items()}
    
    elif isinstance(method, dict):
        # Custom weights
        return method
    
    else:
        # No weighting
        return {c: 1.0 for c in class_counts}

# Example usage:
if __name__ == "__main__":
    # Example class distribution
    class_counts = {'POLITICS': 1000, 'SPORTS': 500, 'TECH': 200}
    
    print("Class Counts:", class_counts)
    print("\nDifferent Weighting Methods:")
    
    for method in ['balanced', 'inverse', 'log_balanced', 'sqrt_balanced']:
        weights = calculate_class_weights(class_counts, method)
        print(f"\n{method.upper()}:")
        for cls, weight in weights.items():
            print(f"  {cls}: {weight:.3f}")