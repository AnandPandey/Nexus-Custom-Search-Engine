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

It used about 350 MB of memory after the start, and at most 450 MB during 900 searches, 20 at a time. The very first search after a start takes longer, about 4 s on Render's limits.
These are measurements on a laptop, not on the services themselves.

Render also stops a free service after 15 minutes without visitors, so the first one after a break waits about a minute or two.

**Recommendation:** Azure for Students if you are a full-time university student, because an interviewer then never
waits. Render for a first try, or if you do not want to look after a server.

## 1. Publish the data

The server does not crawl. It gets a small copy of your data: 4,000 pages, starting with the 1,000 essential
articles of Wikipedia and the topics in `seeds/`, only from sites
whose licence allows passing their text on (the list is in `backend/nexus/publish.py`). News sites and others
are left out, because the copy is a public download with the full text of each page. In `backend`:

```
python -m nexus publish data/public --first ../seeds/wikipedia-essential.txt --first ../seeds/wikipedia-topics.txt
python ../deploy/pack_data.py data/public https://github.com/AnandPandey/Nexus-Custom-Search-Engine/releases/download/data-2
```

This writes the data in parts to `data/parts`, and `deploy/data.json` with their addresses and checksum. Upload
the parts first, because a build without it fails:

```
gh release create data-2 data/parts/* --title "Search data" --notes "Text from open-licence sites; see about.html"
```

Then commit and push the project, with `deploy/data.json`.

To update the data later, repeat this with the next number, such as `data-3`. The repository must be public, or the server cannot
download the parts.

## 2a. Render

1. Sign up at [render.com](https://render.com) with GitHub.
2. Choose **New > Blueprint** and this repository. Render reads `render.yaml`; confirm the free plan.
3. Wait for the build, then open the address it shows. Nexus takes that address for its sitemap by itself.

Set `NEXUS_PUBLIC_URL` only if you add a domain of your own.

## 2b. Azure for Students

**Sign up.** Open [Azure for Students][azure] and choose the button to start. Sign in with a Microsoft account, then
prove that you are a student with your university email address. The offer is for full-time students aged 18 or
over, and only one per person. No payment card is needed.

**Create the server.** In the [Azure portal](https://portal.azure.com) search for **Free services**, find the Linux
virtual machine there and choose **Create**. Starting from that page matters: elsewhere the free size is not always
the one selected. Then set:

| Field | Value |
|---|---|
| Resource group | create new: `nexus` |
| Virtual machine name | `nexus` |
| Region | Central India, or another if it is refused |
| Image | Ubuntu Server 24.04 LTS, x64 |
| Size | `B2ats_v2`, or `B1s` if it is not offered |
| Authentication | SSH public key, user `azureuser`, generate a new key pair |
| Inbound ports | SSH (22), HTTP (80), HTTPS (443) |

Choose **Review + create**, then **Create**, and download the private key. It opens your server, so keep it out of
the project folder and never share it.

**Give it a name.** On the server's page choose **Properties**, then the public IP address. Enter a DNS name label, such
as `nexus-yourname`, and save. The address is then `nexus-yourname.centralindia.cloudapp.azure.com`.

**Protect port 22.** Under **Networking**, change the source of the SSH rule from Any to your own IP address.

**Install Nexus.** Connect from PowerShell on your computer, with the path of your key:

```
ssh -i $HOME\Downloads\nexus_key.pem azureuser@nexus-yourname.centralindia.cloudapp.azure.com
```

Then run these two lines on the server. The script adds swap, installs Docker and starts Nexus with HTTPS:

```
git clone https://github.com/AnandPandey/Nexus-Custom-Search-Engine
bash Nexus-Custom-Search-Engine/deploy/setup.sh nexus-yourname.centralindia.cloudapp.azure.com
```

Run the second line again to update Nexus later.

**Watch the credit.** The server is free for 750 hours a month, which is all month, for 12 months. Its public address is
not listed among the free services, and a larger disk than the free one is not free either, so both can use some
of the $100. Look at **Cost Management** after a few days. To stop all costs, delete the resource group `nexus`.

The script works on any other Ubuntu server too.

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
