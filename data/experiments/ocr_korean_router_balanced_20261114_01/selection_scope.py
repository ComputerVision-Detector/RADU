def scope_flags(escaped,new,previous,parent):
    korean_ok=escaped==0 and new['korean_errors']<=min(parent['korean_errors'],previous['korean_errors'])
    mixed_ok=new['errors']<=min(parent['errors'],previous['errors']) and new['exact']>=parent['exact']
    return korean_ok,mixed_ok
