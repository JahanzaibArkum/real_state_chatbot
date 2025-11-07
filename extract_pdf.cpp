#include <iostream>
#include <memory>
#include <poppler/cpp/poppler-document.h>
#include <poppler/cpp/poppler-page.h>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <pdf_file>" << std::endl;
        return 1;
    }

    std::string pdf_path = argv[1];

    // load_from_file returns poppler::document*
    std::unique_ptr<poppler::document> doc(poppler::document::load_from_file(pdf_path));
    if (!doc) {
        std::cerr << "Failed to load PDF: " << pdf_path << std::endl;
        return 1;
    }

    int num_pages = doc->pages();

    for (int i = 0; i < num_pages; ++i) {

        // create_page returns poppler::page*
        std::unique_ptr<poppler::page> page(doc->create_page(i));
        if (!page) continue;

        // Extract text
        poppler::ustring utext = page->text();
        auto utf8_data = utext.to_utf8();   

        // Convert byte array to string
        std::string text(utf8_data.begin(), utf8_data.end());
        std::cout << text << "\n\n";
    }

    return 0;
}
