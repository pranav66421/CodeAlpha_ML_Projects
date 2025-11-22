import tkinter as tk
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps
import matplotlib.pyplot as plt # We will use this to show you what the AI sees!

model = tf.keras.models.load_model('final_model.h5')

# Mapping 0-46 to characters
mapping = {
    0:'0', 1:'1', 2:'2', 3:'3', 4:'4', 5:'5', 6:'6', 7:'7', 8:'8', 9:'9',
    10:'A', 11:'B', 12:'C', 13:'D', 14:'E', 15:'F', 16:'G', 17:'H', 18:'I', 19:'J',
    20:'K', 21:'L', 22:'M', 23:'N', 24:'O', 25:'P', 26:'Q', 27:'R', 28:'S', 29:'T',
    30:'U', 31:'V', 32:'W', 33:'X', 34:'Y', 35:'Z',
    36:'a', 37:'b', 38:'d', 39:'e', 40:'f', 41:'g', 42:'h', 43:'n', 44:'q', 45:'r', 46:'t'
}

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("High Accuracy Handwriting AI")
        
        # Canvas setup
        self.canvas = tk.Canvas(root, width=300, height=300, bg='black')
        self.canvas.pack()
        
        self.image = Image.new("L", (300, 300), 0)
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        
        btn_frame = tk.Frame(root)
        btn_frame.pack()
        tk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Predict", command=self.predict).pack(side=tk.LEFT)
        
        self.label_result = tk.Label(root, text="Draw Digit/Letter", font=("Helvetica", 18))
        self.label_result.pack()

    def paint(self, event):
        # Thicker brush (25px) is crucial for MNIST-style thickness
        r = 12
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        self.canvas.create_oval(x1, y1, x2, y2, fill='white', outline='white')
        self.draw.ellipse([x1, y1, x2, y2], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (300, 300), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.label_result.config(text="Draw Digit/Letter")

    def smart_process(self, img):
        # 1. Convert to numpy to find where the drawing is
        img_array = np.array(img)
        
        # Find indices of non-zero pixels (the white drawing)
        coords = cv2_get_bbox(img_array) # Custom logic below acts like cv2.boundingRect
        
        if coords is None: return None # Canvas is empty

        x_min, x_max, y_min, y_max = coords
        
        # 2. Crop the image to just the character
        cropped = img.crop((x_min, y_min, x_max, y_max))
        
        # 3. Resize maintaining aspect ratio to fit inside 20x20 box
        width, height = cropped.size
        if width > height:
            new_w = 20
            new_h = int(height * (20 / width))
        else:
            new_h = 20
            new_w = int(width * (20 / height))
            
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # 4. Paste into center of 28x28 black image
        final_img = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        final_img.paste(resized, (paste_x, paste_y))
        
        return final_img

    def predict(self):
        processed_img = self.smart_process(self.image)
        
        if processed_img is None:
            self.label_result.config(text="Canvas is empty!")
            return

        # DEBUG: Show what the AI sees (Uncomment next line to see a popup)
        # plt.imshow(processed_img, cmap='gray'); plt.show()

        img_array = np.array(processed_img)
        img_array = img_array.astype('float32') / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        prediction = model.predict(img_array)
        index = np.argmax(prediction)
        confidence = np.max(prediction)
        
        char = mapping.get(index, "?")
        self.label_result.config(text=f"Prediction: {char} ({confidence*100:.1f}%)")

def cv2_get_bbox(img_arr):
    # Helper to find the bounding box without OpenCV
    rows = np.any(img_arr, axis=1)
    cols = np.any(img_arr, axis=0)
    if not np.any(rows): return None # Empty
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    return x_min, x_max + 1, y_min, y_max + 1

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()