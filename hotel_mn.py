import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

data = pd.read_csv("hotel_dataset.csv")

feature_cols = ['rooms_available','distance_city_center_km','star_rating','guest_capacity','has_wifi','has_pool','has_parking']
X = data[feature_cols]
y = data['room_price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = Sequential([
    Dense(20, activation='relu', input_shape=(X_scaled.shape[1],)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_scaled, y, epochs=250, verbose=0)

root = tk.Tk()
root.title("🌟 Mini AI Hotel Management System")
root.geometry("750x650")
root.configure(bg="#f0f8ff")

header = tk.Label(root, text="Hotel Management System", font=("Helvetica", 20, "bold"), bg="#4da6ff", fg="white")
header.pack(fill='x', pady=5)

# Room Selection
tk.Label(root, text="Select Room Number:", font=("Helvetica", 12, "bold"), bg="#f0f8ff").pack(pady=5)
room_var = tk.StringVar()
room_dropdown = ttk.Combobox(root, textvariable=room_var, values=list(data['room_no']), width=10)
room_dropdown.pack()

# Features Frame
frame_features = tk.Frame(root, bg="#f0f8ff", bd=2, relief="groove")
frame_features.pack(pady=10, padx=10, fill='x')

labels = ['Rooms Available', 'Distance from City Center', 'Star Rating', 'Guest Capacity']
entries = {}
for i, label in enumerate(labels):
    tk.Label(frame_features, text=label+":", font=("Helvetica", 11), bg="#f0f8ff").grid(row=i, column=0, sticky='e', padx=5, pady=5)
    entry = tk.Entry(frame_features, width=10, font=("Helvetica", 11))
    entry.grid(row=i, column=1, padx=5, pady=5)
    entries[label] = entry

# Amenities with Icons (basic emojis)
amenity_frame = tk.Frame(root, bg="#f0f8ff")
amenity_frame.pack(pady=5)
tk.Label(amenity_frame, text="Amenities:", font=("Helvetica", 12, "bold"), bg="#f0f8ff").grid(row=0, column=0, sticky='w')

wifi_var = tk.IntVar()
pool_var = tk.IntVar()
parking_var = tk.IntVar()

tk.Checkbutton(amenity_frame, text="📶 WiFi", variable=wifi_var, bg="#f0f8ff", font=("Helvetica", 11)).grid(row=1, column=0, sticky='w')
tk.Checkbutton(amenity_frame, text="🏊 Pool", variable=pool_var, bg="#f0f8ff", font=("Helvetica", 11)).grid(row=1, column=1, sticky='w')
tk.Checkbutton(amenity_frame, text="🅿️ Parking", variable=parking_var, bg="#f0f8ff", font=("Helvetica", 11)).grid(row=1, column=2, sticky='w')

# Result Display
result_text = tk.StringVar()
result_label = tk.Label(root, textvariable=result_text, font=("Helvetica", 12, "bold"), justify="left", bg="#f0f8ff", fg="#004080")
result_label.pack(pady=10)

# Price Graph
fig, ax = plt.subplots(figsize=(4,2))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack(pady=10)

def update_graph(actual, predicted):
    ax.clear()
    ax.bar(['Actual Price', 'Predicted Price'], [actual, predicted], color=['#4da6ff','#ff9966'])
    ax.set_ylabel('Price ($)')
    ax.set_ylim(0, max(actual, predicted)*1.2)
    ax.set_title('Room Price Comparison', fontsize=10)
    canvas.draw()

def update_features(*args):
    try:
        room_no = int(room_var.get())
        room = data[data['room_no'] == room_no]
        if room.empty:
            messagebox.showerror("Error", f"Room {room_no} not found!")
            return
        info = room.iloc[0]
        entries['Rooms Available'].delete(0, tk.END)
        entries['Rooms Available'].insert(0, info['rooms_available'])
        entries['Distance from City Center'].delete(0, tk.END)
        entries['Distance from City Center'].insert(0, info['distance_city_center_km'])
        entries['Star Rating'].delete(0, tk.END)
        entries['Star Rating'].insert(0, info['star_rating'])
        entries['Guest Capacity'].delete(0, tk.END)
        entries['Guest Capacity'].insert(0, info['guest_capacity'])
        wifi_var.set(info['has_wifi'])
        pool_var.set(info['has_pool'])
        parking_var.set(info['has_parking'])
        predict_price(actual=info['room_price'])
    except ValueError:
        pass

def predict_price(*args, actual=None):
    try:
        room_features = [
            float(entries['Rooms Available'].get()),
            float(entries['Distance from City Center'].get()),
            float(entries['Star Rating'].get()),
            float(entries['Guest Capacity'].get()),
            wifi_var.get(),
            pool_var.get(),
            parking_var.get()
        ]
        room_scaled = scaler.transform([room_features])
        predicted = model.predict(room_scaled)[0][0]
        if actual is None:
            # Keep previous actual if not provided
            result_text.set(result_text.get().split('\n')[0] + f"\nPredicted Price: ${predicted:.2f}")
            actual = float(result_text.get().split('\n')[0].split('$')[-1])
        else:
            result_text.set(f"Actual Price: ${actual}\nPredicted Price: ${predicted:.2f}")
        update_graph(actual, predicted)
    except:
        pass

room_dropdown.bind("<<ComboboxSelected>>", update_features)
for entry in entries.values():
    entry.bind("<KeyRelease>", lambda event: predict_price())
wifi_var.trace_add("write", lambda *args: predict_price())
pool_var.trace_add("write", lambda *args: predict_price())
parking_var.trace_add("write", lambda *args: predict_price())

result_text.set("Select a room to see details and predicted price")
root.mainloop()
