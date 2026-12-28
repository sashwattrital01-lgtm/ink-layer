import { test, expect } from "@playwright/test";
test("Predict a held-out image and edit a pixel", async ({ page }) => {
  await page.goto("/");
  const res = page.waitForResponse((r) => r.url().endsWith("/predict"));
  await page.getByRole("button", { name: "Predict digit" }).click();
  const d = await (await res).json();
  await expect(page.getByTestId("digit")).toHaveText(String(d.digit));
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  await page.getByLabel("Pixel 9", { exact: true }).click();
  await expect(page.getByLabel("Pixel 9", { exact: true })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.getByTestId("digit")).toHaveCount(0);
});
