# Putting Nexus online for free

Nexus needs about half a gigabyte of memory, about 250 MB of disk for its data, and some processor time for every
search. That rules out most free offers. Checked on 1 January 2027 on the providers' own pages; offers
change, so look again before you sign up.

| Service | Free offer | Payment card | Nexus on it |
|---|---|---|---|
| [Azure for Students][azure] | $100 a year, and 750 hours a month of a small server (1 GB) for 12 months | no | always on; you look after a server |
| [Render][render] | 512 MB, a tenth of a processor | not asked for in its guide to free services | slow, see below; simplest to set up |
| [Google Cloud Run][run] | 50 hours of work a month with one processor | expect to need one | fast; starts on demand; costs money above the limit |
| [Oracle Cloud][oracle] | 2 processors, 12 GB | [yes][oraclefaq] | fastest; idle servers can be taken back |
| [Hugging Face Spaces][hf] | none for apps like this: needs the paid PRO plan | | |

Measured in Docker on a laptop with the limits of each service (4,000 pages):

| Limits | Ready after a start | A new search | A repeated search |
|---|---|---|---|
| 1 processor, 1 GB (like Cloud Run) | 5 s | 0.2 to 0.5 s | about 1 ms |
| 0.1 processor, 512 MB (Render free) | 44 s | 1 to 3.5 s | about 1 ms |

It used about 420 MB of memory. The very first search after a start takes longer, about 4 s on Render's limits.
These are measurements on a laptop, not on the services themselves.

Render also stops a free service after 15 minutes without visitors, so the first one after a break waits about a minute or two.

**Recommendation:** Azure for Students if you are a full-time university student, because an interviewer then never
waits. Render for a first try, or if you do not want to look after a server.

## 1. Publish the data

The server does not crawl. It gets a small copy of your data: the 4,000 most important pages, only from sites
whose licence allows passing their text on (the list is in `backend/nexus/publish.py`). News sites and others
are left out, because the copy is a public download with the full text of each page. In `backend`:

```
python -m nexus publish data/public
python ../deploy/pack_data.py data/public https://github.com/AnandPandey/Nexus-Custom-Search-Engine/releases/download/data-1/nexus-data.tar.gz
```

This writes `data/nexus-data.tar.gz` and `deploy/data.json`, which holds its address and checksum. Upload
the file first, because a build without it fails:

```
gh release create data-1 data/nexus-data.tar.gz --title "Search data" --notes "Text from open-licence sites; see about.html"
```

Then commit and push the project, with `deploy/data.json`.

To update the data later, repeat this with `data-2`. The repository must be public, or the server cannot
download the file.

## 2a. Render

1. Sign up at [render.com](https://render.com) with GitHub.
2. Choose **New > Blueprint** and this repository. Render reads `render.yaml`; confirm the free plan.
3. Wait for the build, then open the address it shows. Nexus takes that address for its sitemap by itself.

Set `NEXUS_PUBLIC_URL` only if you add a domain of your own.

## 2b. Azure for Students, or any other server

1. Sign up at [Azure for Students][azure] with your university address.
2. Create a virtual machine: Ubuntu LTS, size `B2ats_v2` (the AMD one in the free list). Use an SSH key. Open ports
   80 and 443. Allow port 22 only from your own address.
3. On its public IP address, set a DNS name label. The server is then `LABEL.REGION.cloudapp.azure.com`.
4. Connect, install [Docker](https://docs.docker.com/engine/install/ubuntu/) and add 2 GB of swap, because 1 GB
   is tight while the image is built.
5. Start it. Caddy gets the HTTPS certificate by itself:

```
git clone https://github.com/AnandPandey/Nexus-Custom-Search-Engine && cd Nexus-Custom-Search-Engine
SITE=LABEL.REGION.cloudapp.azure.com docker compose -f deploy/compose.yaml up -d --build
```

Set a budget alert in Azure first. The disk and the public address can use some of the credit. After 12 months
the free hours end.

## 3. Let search engines find it

1. Open `/robots.txt` and `/sitemap.xml` on your site: both must show the public address.
2. Add the site to [Google Search Console](https://search.google.com/search-console) and
   [Bing Webmaster Tools](https://www.bing.com/webmasters), and submit `/sitemap.xml`.
3. Put the address in the "About" box of the GitHub repository and in your profiles.

## What is different online

- Searches and clicks are not logged (`NEXUS_QUERY_LOG=off`).
- There is no limit on requests per visitor. If someone floods the site, it gets slow; on Render and on the student
  offer that cannot run up a bill on a card. On Cloud Run, set the maximum number of instances to 1.

[azure]: https://azure.microsoft.com/en-us/free/students
[render]: https://render.com/docs/free
[run]: https://cloud.google.com/run/pricing
[oracle]: https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
[oraclefaq]: https://www.oracle.com/cloud/free/faq/
[hf]: https://huggingface.co/docs/hub/en/spaces-overview
