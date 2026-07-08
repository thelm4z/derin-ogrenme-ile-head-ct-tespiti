# ER diagramını tekrar oluştur
er = Digraph('ER_Diagram', filename='/mnt/data/er_diagram', format='png')

# Varlıkları ekle
er.node('User', 'Kullanıcı (User)\n- KullanıcıID (PK)\n- Ad\n- Soyad\n- Adres\n- Telefon\n- Üniversite\n- Bölüm', shape='rectangle', style='filled', fillcolor='lightblue')
er.node('Book', 'Kitap (Book)\n- KitapID (PK)\n- KitapAdı\n- Yazar\n- BasımYılı\n- Yayınevi\n- Kategori', shape='rectangle', style='filled', fillcolor='lightgreen')
er.node('LoanTransaction', 'Ödünç İşlemi (LoanTransaction)\n- İşlemID (PK)\n- KullanıcıID (FK)\n- KitapID (FK)\n- ÖdünçAlmaTarihi\n- İadeTarihi', shape='rectangle', style='filled', fillcolor='lightcoral')
er.node('Category', 'Kategori (Category)\n- KategoriID (PK)\n- KategoriAdı', shape='rectangle', style='filled', fillcolor='lightyellow')

# İlişkileri ekle
er.edge('User', 'LoanTransaction', label='1 - N')
er.edge('Book', 'LoanTransaction', label='1 - N')
er.edge('Category', 'Book', label='1 - N')

# Görseli kaydet ve göster
er_path = "/mnt/data/er_diagram.png"
er.render(er_path, format='png', cleanup=True)
er_path
