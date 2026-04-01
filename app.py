import gradio as gr
from geoclip import GeoCLIP
import os

print("GeoCLIP Modeli Yükleniyor... (Bu işlem 1-2 dakika sürebilir)")
model = GeoCLIP()
print("Model Başarıyla Yüklendi!")

def tahmin_et(image_path):
    if image_path is None:
        return "Lütfen bir görsel yükleyin."
    
    # GeoCLIP ile konum tahmini yap
    top_pred_gps, top_pred_prob = model.predict(image_path, top_k=5)
    
    sonuc = "### 🌍 Yapay Zeka Konum Tahminleri\n\n"
    for i in range(5):
        lat, lon = top_pred_gps[i]
        prob = float(top_pred_prob[i]) * 100
        
        # Google Haritalar linki oluştur
        maps_url = f"https://www.google.com/maps?q={lat},{lon}"
        
        sonuc += f"**{i+1}. İhtimal (Olasılık: %{prob:.2f})**\n"
        sonuc += f"📍 [{lat:.4f}, {lon:.4f} - Google Haritalarda Gör]({maps_url})\n\n"
        
    return sonuc

# Web Arayüzünü Tanımla
arayuz = gr.Interface(
    fn=tahmin_et,
    inputs=gr.Image(type="filepath", label="Fotoğraf Yükle"),
    outputs=gr.Markdown(),
    title="🔍 SerkanMaps: AI Konum Bulucu",
    description="Herhangi bir manzara veya sokak fotoğrafı yükleyin, yapay zeka bunun dünya üzerinde nerede çekildiğini tahmin etsin."
)

if __name__ == "__main__":
    # Railway'in atadığı portu al
    port = int(os.environ.get("PORT", 7860))
    arayuz.launch(server_name="0.0.0.0", server_port=port)
