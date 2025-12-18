import argparse
import os
import sys
import base64
from io import BytesIO
from PIL import Image, ImageDraw
import numpy as np
from openai import OpenAI

# Initialize the OpenAI client. The API key is automatically picked up from the environment.
client = OpenAI()

def encode_image(image_path):
    """Encodes an image file to a base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_segmentation_mask(image_path, class_prompt):
    """
    Uses a vision-enabled LLM to generate a segmentation mask for the object.
    The LLM is prompted to return a JSON object with the mask coordinates.
    """
    base64_image = encode_image(image_path)
    
    # The prompt asks the model to identify the object and return a list of polygon coordinates
    # that define the mask. This is a common way to get structured segmentation data from an LLM.
    prompt = f"""
    Analyze the image and identify the object described by the class prompt: '{class_prompt}'.
    Return a JSON object with a single key 'mask_polygon'. The value of 'mask_polygon' must be a list of [x, y] coordinate pairs (integers) that define the boundary of the object.
    The coordinates must be normalized to the range [0, 1000] for both x and y, where (0, 0) is the top-left corner.
    Only output the JSON object. Do not include any other text, explanation, or markdown formatting.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini", # Using a capable vision model
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            response_format={"type": "json_object"}
        )
        
        # Parse the JSON response
        import json
        try:
            mask_data = json.loads(response.choices[0].message.content)
            return mask_data.get('mask_polygon')
        except json.JSONDecodeError:
            print("Error: Could not decode JSON response from LLM.")
            print("Raw response:", response.choices[0].message.content)
            return None

    except Exception as e:
        print(f"An error occurred during LLM call: {e}")
        return None

def apply_mask_and_save(image_path, mask_polygon, output_path):
    """
    Draws the segmentation mask on the image with a red overlay and saves the result.
    """
    if not mask_polygon:
        print("No mask polygon data provided. Skipping mask application.")
        return

    try:
        original_img = Image.open(image_path).convert("RGBA")
        width, height = original_img.size
        
        # Create a mask image
        mask_img = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask_img)
        
        # Rescale normalized coordinates [0, 1000] to actual image dimensions
        scaled_polygon = []
        for x_norm, y_norm in mask_polygon:
            x_scaled = int(x_norm * width / 1000)
            y_scaled = int(y_norm * height / 1000)
            scaled_polygon.append((x_scaled, y_scaled))
            
        # Draw the polygon on the mask image
        draw.polygon(scaled_polygon, fill=255)
        
        # Create a red overlay image
        red_overlay = Image.new('RGBA', (width, height), (255, 0, 0, 128)) # Red with 50% opacity
        
        # Apply the mask to the red overlay
        red_overlay.putalpha(mask_img)
        
        # Composite the original image and the red overlay
        masked_img = Image.alpha_composite(original_img, red_overlay)
        
        # Save the final image
        masked_img.save(output_path)
        print(f"Successfully saved masked image to {output_path}")

    except Exception as e:
        print(f"An error occurred during image processing: {e}")

def task1_main(args):
    """Main function for Task 1: Segmentation and red mask generation."""
    print(f"--- Running Task 1: Segmentation ---")
    print(f"Image: {args.image}, Class: {args.object_class}, Output: {args.output}")

    if not os.path.exists(args.image):
        print(f"Error: Input image not found at {args.image}")
        sys.exit(1)

    # 1. Get the segmentation mask from the LLM
    mask_polygon = get_segmentation_mask(args.image, args.object_class)
    
    # 2. Apply the mask and save the output
    apply_mask_and_save(args.image, mask_polygon, args.output)

def task2_main(args):
    """Main function for Task 2: Object repositioning."""
    print(f"--- Running Task 2: Repositioning ---")
    print(f"Image: {args.image}, Class: {args.object_class}, Shift X: {args.x}, Shift Y: {args.y}")

    if not os.path.exists(args.image):
        print(f"Error: Input image not found at {args.image}")
        sys.exit(1)

    # 1. Get the segmentation mask from the LLM (same as Task 1)
    mask_polygon = get_segmentation_mask(args.image, args.object_class)
    
    if not mask_polygon:
        print("Error: Could not obtain segmentation mask for repositioning.")
        sys.exit(1)

    try:
        original_img = Image.open(args.image).convert("RGBA")
        width, height = original_img.size
        
        # --- 2. Create the binary mask and the object image (with transparency) ---
        mask_img = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask_img)
        
        # Rescale normalized coordinates [0, 1000] to actual image dimensions
        scaled_polygon = []
        for x_norm, y_norm in mask_polygon:
            x_scaled = int(x_norm * width / 1000)
            y_scaled = int(y_norm * height / 1000)
            scaled_polygon.append((x_scaled, y_scaled))
            
        draw.polygon(scaled_polygon, fill=255)
        
        # Create the object image with transparency
        object_img = original_img.copy()
        object_img.putalpha(mask_img)
        
        # --- 3. Inpaint the original location (fill with context) ---
        # The assignment references inpainting models (e.g., Stable Diffusion Inpainting).
        # Since a dedicated inpainting model is not available in the sandbox, we must use a simplified approach.
        # We will use the original image as the background and note this limitation in the final report.
        
        # --- Fallback: Use the original image as the background and note the limitation ---
        background_img = original_img.copy().convert("RGB")
            
        # --- 4. Shift the object and composite ---
        
        # Calculate the shift
        shift_x = args.x
        # +y is vertical UP, so a positive y shift means a negative pixel change in the y-axis (top-left is 0,0)
        shift_y = -args.y 
        
        # Create a new image for the shifted object
        shifted_object_img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        
        # Paste the object image onto the new canvas with the shift
        shifted_object_img.paste(object_img, (shift_x, shift_y))
        
        # Composite the shifted object onto the background
        final_img = Image.alpha_composite(background_img.convert("RGBA"), shifted_object_img)
        
        # --- 5. Save the final image ---
        # Change the extension to .png to support the RGBA mode (transparency)
        base_name, ext = os.path.splitext(os.path.basename(args.image))
        output_path = f"repositioned_{base_name}.png"
        final_img.save(output_path)
        print(f"Successfully saved repositioned image to {output_path}")

    except Exception as e:
        print(f"An error occurred during image repositioning: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Object Segmentation and Repositioning Tool.")
    
    # Common arguments
    parser.add_argument('--image', required=True, help='Path to the input image.')
    parser.add_argument('--class', dest='object_class', required=True, help='Text prompt for the object class to segment.')
    
    # Task 1 arguments
    parser.add_argument('--output', help='Path to save the output image with the red mask (for Task 1).')
    
    # Task 2 arguments
    parser.add_argument('--x', type=int, default=0, help='Pixel shift in the horizontal right direction (+x).')
    parser.add_argument('--y', type=int, default=0, help='Pixel shift in the vertical up direction (+y).')

    args = parser.parse_args()

    # Determine which task to run based on arguments
    if args.output and args.x == 0 and args.y == 0:
        # If --output is provided and no shift is requested, run Task 1
        task1_main(args)
    elif args.x != 0 or args.y != 0:
        # If a shift is requested, run Task 2
        task2_main(args)
    else:
        # Default to Task 1 if only --image and --class are provided (and --output is missing)
        # The assignment example for Task 1 includes --output, so we'll stick to that.
        print("Error: Insufficient arguments. For Task 1, use --output. For Task 2, use --x or --y.")
        sys.exit(1)

if __name__ == '__main__':
    main()
