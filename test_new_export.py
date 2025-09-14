#!/usr/bin/env python3
import os
import sys
import cv2
import numpy as np
import paddle
from paddle import inference

def test_new_exported_model():
    # Model path
    model_dir = "./PP-OCRv5_server_rec_infer/"
    
    # Check if model files exist
    model_file = os.path.join(model_dir, "inference.pdmodel")
    params_file = os.path.join(model_dir, "inference.pdiparams")
    
    if not os.path.exists(model_file):
        print(f"Model file not found: {model_file}")
        return False
    
    if not os.path.exists(params_file):
        print(f"Params file not found: {params_file}")
        return False
    
    print("✅ New exported model files found successfully!")
    print(f"Model file: {model_file}")
    print(f"Params file: {params_file}")
    
    # Test image path
    test_image = "./ocr_dataset/images/nitish_6177.jpg"
    if not os.path.exists(test_image):
        print(f"Test image not found: {test_image}")
        return False
    
    print(f"✅ Test image found: {test_image}")
    
    # Load and preprocess image
    img = cv2.imread(test_image)
    if img is None:
        print("Failed to load test image")
        return False
    
    # Resize to model input size
    img = cv2.resize(img, (320, 48))
    img = img.transpose((2, 0, 1))  # HWC to CHW
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    
    print(f"✅ Image preprocessed successfully. Shape: {img.shape}")
    
    # Create inference predictor
    config = inference.Config(model_file, params_file)
    config.enable_use_gpu(100, 0)
    config.enable_memory_optim()
    
    predictor = inference.create_predictor(config)
    
    # Get input/output info
    input_names = predictor.get_input_names()
    output_names = predictor.get_output_names()
    
    print(f"✅ Model loaded successfully!")
    print(f"Input names: {input_names}")
    print(f"Output names: {output_names}")
    
    # Run inference
    input_tensor = predictor.get_input_handle(input_names[0])
    input_tensor.reshape(img.shape)
    input_tensor.copy_from_cpu(img)
    
    predictor.run()
    
    # Get output
    output_tensor = predictor.get_output_handle(output_names[0])
    output_data = output_tensor.copy_to_cpu()
    
    print(f"✅ Inference completed successfully!")
    print(f"Output shape: {output_data.shape}")
    
    # Check if this is the best accuracy model by looking at output characteristics
    # The best model should have high confidence predictions
    max_probs = np.max(output_data, axis=2)
    avg_max_prob = np.mean(max_probs)
    print(f"Average max probability: {avg_max_prob:.4f}")
    
    if avg_max_prob > 0.8:
        print("✅ This appears to be the best accuracy model (high confidence predictions)")
    else:
        print("⚠️  This might not be the best accuracy model (lower confidence predictions)")
    
    return True

if __name__ == "__main__":
    print("🧪 Testing newly exported model...")
    success = test_new_exported_model()
    if success:
        print("🎉 New model export and testing completed successfully!")
        print("📁 Model location: ./PP-OCRv5_server_rec_infer/")
    else:
        print("❌ Model testing failed!")
        sys.exit(1)
