"""
Utility functions for project.
"""
import os

def ensure_dirs(dirs):
    """Create directories if they don't exist.
    
    Args:
        dirs (list): List of directory paths to create
    """
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ Required directories are ensured.")