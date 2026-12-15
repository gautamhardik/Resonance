# How to Contribute

This project uses a fork-and-branch workflow.

1. You **fork** this repository and open your **first PR against `main`**.
2. The mentor then creates a **personal branch named after your GitHub username** in this repository.
3. For all later work, open PRs **against your own branch, never `main`**.

---

## Part 1: First PR (against `main`)

### 1. Fork the repository
Click **Fork** (top right of this repo on GitHub). This creates a copy under your account.

### 2. Clone your fork
```bash
git clone https://github.com/<your-username>/Voice-Cloning_TL.git
cd Voice-Cloning_TL
```

### 3. Add this repository as `upstream`
This lets you pull your personal branch later.
```bash
git remote add upstream https://github.com/kkBansal1503/Voice-Cloning_TL.git
git remote -v
```
You should see both `origin` (your fork) and `upstream` (this repo).

### 4. Create a branch named after your username
```bash
git checkout -b <your-username>
```

### 5. Make your first change, commit, and push
```bash
git add .
git commit -m "Add first changes"
git push origin <your-username>
```

### 6. Open the PR against `main`
1. Go to your fork on GitHub and click **Compare & pull request**.
2. Make sure the **base repository** is this repo and the **base branch** is `main`.
3. Click **Create pull request**.

Now wait for the mentor to create your personal branch `<your-username>` in this repository.
Do not start Part 2 until your branch exists.

---

## Part 2: All later work (against your own branch)

### 1. Get the latest version of your branch
```bash
git fetch upstream
```

### 2. Create a new working branch from it
```bash
git checkout -b <your-username>-<short-topic> upstream/<your-username>
```
Example:
```bash
git checkout -b aman-xtts-finetuning upstream/aman
```

### 3. Make changes, commit, and push
```bash
git add .
git commit -m "Describe your change"
git push origin <your-username>-<short-topic>
```

### 4. Open the PR against your own branch
1. Go to your fork on GitHub and click **Compare & pull request**.
2. Set the **base repository** to this repo.
3. Set the **base branch** to `<your-username>`, **not `main`**.
4. Click **Create pull request**.

### 5. Next piece of work
Repeat from Part 2, step 1.

---

## If your PR shows the wrong base branch
## Pull Request Checklist

Before submitting a pull request, make sure:

- [ ] My changes are saved and committed.
- [ ] I have pushed my working branch to my fork.
- [ ] I have selected the correct base repository.
- [ ] My first PR targets main.
- [ ] All future PRs target my personal branch.
On the PR page, click **Edit** next to the title, change the base branch to `<your-username>`, and save.
