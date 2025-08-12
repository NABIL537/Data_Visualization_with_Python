import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

def get_html_content(url):
    "Fetch HTML content from a Wikipedia page."
    response = requests.get(url)
    response.raise_for_status()
    return response.text

def extract_title(soup):
    """Extract the article title."""
    title_tag = soup.find('h1', id='firstHeading')
    return title_tag.text.strip() if title_tag else None

def extract_text_by_headings(soup):
    """
    Extract article text grouped by headings.
    Returns a dict: {heading: [paragraphs]}.
    Paragraphs before any heading are grouped under 'Introduction'.
    """
    content_div = soup.find('div', id='mw-content-text')
    if not content_div:
        return {}

    text_by_heading = {}
    current_heading = "Introduction"
    text_by_heading[current_heading] = []

    for element in content_div.find_all(['h2', 'h3', 'p'], recursive=True):
        if element.name in ['h2', 'h3']:
            # Headings have a span with class "mw-headline" inside, get its text
            headline = element.find(class_="mw-headline")
            if headline:
                current_heading = headline.text.strip()
                if current_heading not in text_by_heading:
                    text_by_heading[current_heading] = []
        elif element.name == 'p':
            paragraph_text = element.get_text(strip=True)
            if paragraph_text:
                text_by_heading[current_heading].append(paragraph_text)

    # Remove empty headings with no paragraphs
    text_by_heading = {k:v for k,v in text_by_heading.items() if v}
    return text_by_heading

def collect_internal_links(soup):
    """
    Collect all internal Wikipedia links.
    Internal links start with "/wiki/" but exclude special pages like Help:, File:, etc.
    """
    base_url = "https://en.wikipedia.org"
    internal_links = set()
    for a_tag in soup.find_all('a', href=True):
        href = a_tag['href']
        # Valid internal wiki links start with /wiki/ but not /wiki/Special:, /wiki/Help: etc.
        if href.startswith("/wiki/") and not any(prefix in href for prefix in [":", "#", "Help:", "File:", "Special:", "Talk:", "Category:", "Portal:", "Template:", "Template_talk:", "Wikipedia:", "Draft:"]):
            full_url = urljoin(base_url, href)
            internal_links.add(full_url)
    return sorted(internal_links)

def scrape_wikipedia_page(url):
    """Main function that wraps all steps for a Wikipedia URL."""
    html_content = get_html_content(url)
    soup = BeautifulSoup(html_content, 'html.parser')

    title = extract_title(soup)
    text_by_headings = extract_text_by_headings(soup)
    internal_links = collect_internal_links(soup)

    return {
        'html_content': html_content,
        'title': title,
        'text_by_headings': text_by_headings,
        'internal_links': internal_links
    }

# Test the function
if __name__ == "__main__":
    test_url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
    data = scrape_wikipedia_page(test_url)

    print(f"Title: {data['title']}")
    print("\nHeadings and first paragraph snippet:")
    for heading, paragraphs in data['text_by_headings'].items():
        print(f"- {heading}: {paragraphs[0][:100]}...")

    print(f"\nNumber of internal links collected: {len(data['internal_links'])}")
    print(f"First 5 internal links:\n" + "\n".join(data['internal_links'][:5]))
