// Unité de chaque variable. Les noms sont dans i18n/*.json (var.<nom>) ; sans mention, l'unité est le point de base.
const U = { bn: "rrp_bn rrp_chg rrp_chg5 srf_bn srf_lag1 fed_repo_net settle_total settle_bills settle_coupons mature_total net_settle net_bills net_coupons net_settle_5d net_settle_next1 net_settle_next5 tga_bn tga_chg1 tga_chg5 reserves_bn reserves_chg4w fed_assets_chg4w other_rrp_bn",
  pct: "sofr_volume_chg tgcr_volume_chg effr_volume_chg iorb_level", ratio: "bgcr_volume_share reserves_ratio", sd: "sofr_volume_z", points: "vix vix_chg5", none: "rrp_log", weekday: "weekday",
  bool: "month_end quarter_end year_end month_start quarter_start year_start mid_month_settle tax_date", n: "bdays_to_month_end bday_of_month days_since_prev days_to_next month days_to_fomc days_since_fomc" };
const UNIT = new Map(Object.entries(U).flatMap(([u, names]) => names.split(" ").map(n => [n, u])));
export const unitOf = name => UNIT.get(name) || "bp";
export const PART_UNITS = { courbe: "bp", normal: "bp" };
